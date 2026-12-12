#pragma once

// ObjectRoute: one keyspace's key -> object route, its group index, and the
// lock that guards each key.
//
// The lock belongs to the key, not to an object. Every key the route knows has
// one KeySlot: a lock and, while the key holds an object, that object's record.
// A slot outlives the objects published in it, so a writer can lock a key that
// holds no object yet, replace an object without a window in which the key is
// absent, and tear one down by clearing the record. While a slot exists it is
// the only one for its key, so holding its lock excludes every other access to
// the key, the record and its group membership.
//
// Each publication gets a Generation, unique within the route, so code that
// lets go of a key and comes back later (a scan that evicts afterwards, a
// durable callback) names the object it judged with an ObjectRef and acts only
// while that same publication is still there.
//
// Locking: a stripe lock is held only to find, create or drop a slot, and
// across a cursor, which only tries slot locks while it holds one. Nothing
// waits for a slot lock while holding a stripe lock, so a slot holder may
// still look up other keys. A thread holds at most one slot lock at a time (a
// cursor holds the one it stands on), since two writers each holding one key
// and waiting for the other's would deadlock. The group index is a leaf under
// a slot lock.
//
// Layout: every key costs one allocation. Its slot lives in its stripe's map
// node, next to the key it is filed under, and holds the object inline. Guards
// and cursors keep a slot in the map with a SlotHandle. The slot counts its
// handles and whether it holds an object in one word, so the release of the
// last handle on a slot with no object sees that it is the last one and drops
// the slot from the map; nothing else ever does.
//
// Lifetime: guards and cursors point into the route, so its owner keeps it
// alive for as long as any of them exists; a route destroyed under one aborts.
//
// Owner state: every slot also carries a few words and two list hooks for the
// route's owner (see SlotOwnerState), which the route stores and never reads.
// The owner keeps them in step with each write through the RouteObserver, so
// they describe the key as of the last write guard released on it.

#include <array>
#include <atomic>
#include <bit>
#include <cassert>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <shared_mutex>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include <boost/intrusive/list.hpp>
#include <glog/logging.h>

#include "common/shrink_buckets.h"
#include "common/transparent_string_hash.h"
#include "metadata/group_index.h"
#include "metadata/object_state.h"
#include "mutex.h"
#include "object_metadata.h"

namespace mooncake {

// How a key is locked: shared to read it, exclusive to write it.
enum class LockMode { kRead, kWrite };

namespace test {
struct ObjectRouteTestPeer;
}  // namespace test

namespace route {

// Names one publication of a key within a route. Never reused, never
// persisted: a restore assigns fresh ones.
using Generation = uint64_t;

// A publication, named so it can be found again after its lock is let go.
struct ObjectRef {
    std::string key;
    Generation generation{0};
};

// Per-slot filing record owned by the namespace's EvictionIndex. Stored inline
// on KeySlot so filing a key allocates no node of its own.
struct SlotEvictionState {
    bool filed{false};
    uint16_t shard{0};
    int64_t rank{0};
    uint64_t identity{0};
    uint64_t born_seq{0};
    uint64_t refile_seq{0};
    void* group{nullptr};

    bool operator==(const SlotEvictionState&) const noexcept = default;

    void FileStandalone(uint16_t chosen_shard, int64_t at_rank,
                        uint64_t entry_identity, uint64_t born) noexcept {
        *this = SlotEvictionState{
            .filed = true,
            .shard = chosen_shard,
            .rank = at_rank,
            .identity = entry_identity,
            .born_seq = born,
        };
    }

    void FileGroup(uint16_t group_shard, int64_t at_rank,
                   uint64_t entry_identity, void* group_ptr) noexcept {
        *this = SlotEvictionState{
            .filed = true,
            .shard = group_shard,
            .rank = at_rank,
            .identity = entry_identity,
            .group = group_ptr,
        };
    }

    void Clear() noexcept { *this = SlotEvictionState{}; }
};

// What the route's owner keeps on every slot, guarded by the slot lock. The
// route stores it and never reads it; it survives the objects published in the
// slot, so the owner returns it to its initial value once the key holds none,
// before the slot can be dropped.
struct SlotOwnerState {
    // Whether the owner's in-flight list holds the slot.
    bool in_flight_listed{false};
    // Where the owner's eviction index has filed the slot, if at all.
    SlotEvictionState eviction{};
    // Two words for the owner's namespace policy.
    std::array<uint64_t, 2> policy_words{};
};

// A slot's lock as a guard or cursor holds it in `kMode`.
template <LockMode kMode>
using SlotLock = std::conditional_t<kMode == LockMode::kWrite,
                                    std::unique_lock<std::shared_mutex>,
                                    std::shared_lock<std::shared_mutex>>;

class ObjectRoute;
template <LockMode kMode>
class Guard;
using ReadGuard = Guard<LockMode::kRead>;
using WriteGuard = Guard<LockMode::kWrite>;

// One key's lock and, while the key holds an object, its record. A slot lives
// in its stripe's map node and never moves. Only the route and its guards
// reach inside.
class KeySlot {
   public:
    KeySlot() = default;
    KeySlot(const KeySlot&) = delete;
    KeySlot& operator=(const KeySlot&) = delete;

    const std::string& key() const noexcept { return *key_; }
    const SlotOwnerState& owner_state() const noexcept { return owner_; }

   private:
    friend class ObjectRoute;
    friend class SlotHandle;
    friend struct SlotNode;
    template <LockMode>
    friend class Guard;
    friend struct test::ObjectRouteTestPeer;

    // Set in state_ while the slot holds an object.
    static constexpr uint32_t kOccupied = uint32_t{1} << 31;

    // Links the slot into one of its owner's lists. Neither the hook nor the
    // list synchronizes: whatever guards a list guards every hook in it. A
    // safe-link hook asserts it is unlinked when destroyed, and a list unlinks
    // whatever it still holds when it is cleared or destroyed.
    using ListHook = boost::intrusive::list_member_hook<
        boost::intrusive::link_mode<boost::intrusive::safe_link>>;

    // One publication. The metadata is built in place, since it can be
    // neither copied nor moved.
    struct Record {
        template <typename... Args>
        explicit Record(Generation generation, std::string_view key,
                        Args&&... metadata_args)
            : generation(generation),
              metadata(ObjectMetadata::KeyView{key},
                       std::forward<Args>(metadata_args)...) {}

        Generation generation;
        ObjectMetadata metadata;
        ObjectState state;
    };

    // The key the map files this slot under, in the same node.
    const std::string* key_ = nullptr;
    // How many SlotHandles hold the slot, with kOccupied set while record_
    // holds an object; the map's own entry is not a holder. Exactly 1 means a
    // sole holder and no object, so that holder's release drops the slot.
    std::atomic<uint32_t> state_{0};
    mutable std::shared_mutex mutex_;
    std::optional<Record> record_;
    SlotOwnerState owner_;
    // Hook into the owner's in-flight list.
    ListHook in_flight_hook_;
    // Hook into the owner's eviction index.
    ListHook eviction_hook_;

   public:
    // The owner's lists of slots. Each names its hook here, where the hook is
    // accessible, so the slot needs no friend for them. The owner links a slot
    // only while it holds an object, so a slot is never dropped linked.
    using InFlightList = boost::intrusive::list<
        KeySlot, boost::intrusive::member_hook<KeySlot, ListHook,
                                               &KeySlot::in_flight_hook_>>;
    using EvictionList = boost::intrusive::list<
        KeySlot, boost::intrusive::member_hook<KeySlot, ListHook,
                                               &KeySlot::eviction_hook_>>;
};

// Heap-allocated node stored in a stripe's SlotTable. A node never moves while
// in the route, so both the KeySlot address and its key string address stay
// stable across incremental growth and shrink migrations.
struct SlotNode {
    std::unique_ptr<SlotNode> next;
    size_t hash;
    std::string key;
    KeySlot slot;

    SlotNode(std::string_view key_view, size_t key_hash)
        : hash(key_hash), key(key_view) {
        slot.key_ = &key;
    }
    SlotNode(const SlotNode&) = delete;
    SlotNode& operator=(const SlotNode&) = delete;
};

// Minimal power-of-two separate-chaining table for KeySlot nodes.
// Uses `unique_ptr<SlotNode*[]>` (24B, trivially destructible) so Stripe fits
// in 2 cache lines and freeing an empty retired table is O(1) without scanning.
struct SlotTable {
    std::unique_ptr<SlotNode*[]> buckets;
    size_t bucket_count_ = 0;
    size_t count = 0;

    SlotTable() = default;
    explicit SlotTable(size_t bucket_capacity) {
        if (bucket_capacity > 0) {
            const size_t cap = NextPowerOfTwo(bucket_capacity);
            buckets = std::make_unique<SlotNode*[]>(cap);
            bucket_count_ = cap;
        }
    }
    SlotTable(SlotTable&& other) noexcept
        : buckets(std::exchange(other.buckets, nullptr)),
          bucket_count_(std::exchange(other.bucket_count_, 0)),
          count(std::exchange(other.count, 0)) {}
    SlotTable& operator=(SlotTable&& other) noexcept {
        if (this != &other) {
            Clear();
            buckets = std::exchange(other.buckets, nullptr);
            bucket_count_ = std::exchange(other.bucket_count_, 0);
            count = std::exchange(other.count, 0);
        }
        return *this;
    }
    SlotTable(const SlotTable&) = delete;
    SlotTable& operator=(const SlotTable&) = delete;
    ~SlotTable() { Clear(); }

    void Clear() noexcept {
        if (count > 0) {
            for (size_t i = 0; i < bucket_count_; ++i) {
                std::unique_ptr<SlotNode> head(buckets[i]);
                buckets[i] = nullptr;
                while (head) {
                    auto next = std::move(head->next);
                    head = std::move(next);
                }
            }
        }
        buckets.reset();
        bucket_count_ = 0;
        count = 0;
    }

    [[nodiscard]] bool empty() const noexcept { return count == 0; }
    [[nodiscard]] size_t size() const noexcept { return count; }
    [[nodiscard]] size_t bucket_count() const noexcept { return bucket_count_; }

    [[nodiscard]] static constexpr size_t NextPowerOfTwo(size_t n) noexcept {
        if (n <= 16) {
            return 16;
        }
        constexpr size_t kMaxPow2 =
            size_t{1} << (std::numeric_limits<size_t>::digits - 1);
        return n >= kMaxPow2 ? kMaxPow2 : std::bit_ceil(n);
    }

    // Stripes consume the low bits of `hash`; run fmix64 before bucket masking.
    [[nodiscard]] static constexpr size_t MixHash(size_t hash) noexcept {
        uint64_t x = static_cast<uint64_t>(hash);
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdULL;
        x ^= x >> 33;
        x *= 0xc4ceb9fe1a85ec53ULL;
        x ^= x >> 33;
        return static_cast<size_t>(x);
    }

    [[nodiscard]] static constexpr size_t BucketIndex(size_t hash,
                                                      size_t mask) noexcept {
        return MixHash(hash) & mask;
    }

    [[nodiscard]] SlotNode* FindMixed(PrehashedStringView key,
                                      size_t mixed_hash) const noexcept {
        if (bucket_count_ == 0) {
            return nullptr;
        }
        for (SlotNode* node = buckets[mixed_hash & (bucket_count_ - 1)];
             node != nullptr; node = node->next.get()) {
            if (node->hash == key.hash && node->key == key.value) {
                return node;
            }
        }
        return nullptr;
    }

    [[nodiscard]] SlotNode* Find(PrehashedStringView key) const noexcept {
        return FindMixed(key, MixHash(key.hash));
    }

    SlotNode& InsertNode(std::unique_ptr<SlotNode> node) noexcept {
        assert(bucket_count_ > 0);
        const size_t idx = BucketIndex(node->hash, bucket_count_ - 1);
        SlotNode& ref = *node;
        node->next.reset(buckets[idx]);
        buckets[idx] = node.release();
        ++count;
        return ref;
    }

    SlotNode& EmplaceUnique(std::string_view key, size_t hash) {
        if (bucket_count_ == 0) {
            buckets = std::make_unique<SlotNode*[]>(16);
            bucket_count_ = 16;
        }
        return InsertNode(std::make_unique<SlotNode>(key, hash));
    }

    [[nodiscard]] std::unique_ptr<SlotNode> EraseNodeMixed(
        const SlotNode* target, size_t mixed_hash) noexcept {
        if (bucket_count_ == 0) {
            return nullptr;
        }
        const size_t idx = mixed_hash & (bucket_count_ - 1);
        SlotNode* prev = nullptr;
        for (SlotNode* cur = buckets[idx]; cur != nullptr;
             prev = cur, cur = cur->next.get()) {
            if (cur == target) {
                if (prev == nullptr) {
                    buckets[idx] = cur->next.release();
                } else {
                    (void)prev->next.release();
                    prev->next = std::move(cur->next);
                }
                --count;
                return std::unique_ptr<SlotNode>(cur);
            }
        }
        return nullptr;
    }

    [[nodiscard]] std::unique_ptr<SlotNode> EraseNode(
        const SlotNode* target) noexcept {
        return EraseNodeMixed(target, MixHash(target->hash));
    }

    void RehashSync(size_t new_bucket_capacity, SlotTable& dead) {
        const size_t cap = NextPowerOfTwo(new_bucket_capacity);
        auto new_buckets = std::make_unique<SlotNode*[]>(cap);
        const size_t mask = cap - 1;
        for (size_t i = 0; i < bucket_count_; ++i) {
            SlotNode* cur = buckets[i];
            buckets[i] = nullptr;
            while (cur != nullptr) {
                std::unique_ptr<SlotNode> node(cur);
                cur = node->next.release();
                const size_t idx = BucketIndex(node->hash, mask);
                node->next.reset(new_buckets[idx]);
                new_buckets[idx] = node.release();
            }
        }
        dead.buckets = std::move(buckets);
        dead.bucket_count_ = 0;
        dead.count = 0;
        buckets = std::move(new_buckets);
        bucket_count_ = cap;
    }

    template <typename Fn>
    void ForEachNode(Fn&& fn) {
        for (size_t i = 0; i < bucket_count_; ++i) {
            for (SlotNode* node = buckets[i]; node != nullptr;
                 node = node->next.get()) {
                fn(*node);
            }
        }
    }

    template <typename Fn>
    void ForEachNode(Fn&& fn) const {
        for (size_t i = 0; i < bucket_count_; ++i) {
            for (const SlotNode* node = buckets[i]; node != nullptr;
                 node = node->next.get()) {
                fn(*node);
            }
        }
    }
};

// One of a route's stripes: 2 cache lines (128B on x86-64 glibc/libstdc++),
// with CL 0 holding `lock` + control state and CL 1 holding `slots` +
// `rehash_old` + `rehash_idx`. Growth and shrink allocate the target bucket
// array outside `lock` and migrate up to kRehashStep cached-hash nodes per op.
struct alignas(64) Stripe {
    static constexpr size_t kMinIncrementalBucketCount = 1024;
    static constexpr size_t kRehashStep = 16;
    static constexpr size_t kMaxEmptyBucketVisits = kRehashStep * 4;
    static constexpr uint16_t kLoadDenom = 1024;
    static constexpr uint16_t kGrowLoadNumMin = 768;    // 0.75
    static constexpr uint16_t kGrowLoadNumMax = 1004;   // ~0.98
    static constexpr uint16_t kShrinkLoadNumMin = 192;  // 0.1875
    static constexpr uint16_t kShrinkLoadNumMax = 256;  // 0.25
    static constexpr uint8_t kOomBackoffOps = 64;

    mutable std::shared_mutex lock;
    uint16_t grow_load_num = 921;
    uint16_t shrink_load_num = 256;
    std::atomic<bool> rehash_preparing{false};
    std::atomic<uint8_t> rehash_backoff{0};

    alignas(64) SlotTable slots;
    SlotTable rehash_old;
    size_t rehash_idx = 0;

    [[nodiscard]] bool HasOldTableLocked() const noexcept {
        return rehash_old.bucket_count() > 0;
    }
    [[nodiscard]] bool EmptyLocked() const noexcept {
        return slots.empty() && rehash_old.empty();
    }
    [[nodiscard]] size_t TotalSizeLocked() const noexcept {
        return slots.size() + rehash_old.size();
    }
    [[nodiscard]] size_t TotalBucketCountLocked() const noexcept {
        return slots.bucket_count() + rehash_old.bucket_count();
    }

    [[nodiscard]] SlotNode* FindLocked(PrehashedStringView key) const noexcept {
        const size_t mixed = SlotTable::MixHash(key.hash);
        if (rehash_old.empty()) [[likely]] {
            return slots.FindMixed(key, mixed);
        }
        const SlotTable& first =
            rehash_old.size() > slots.size() ? rehash_old : slots;
        const SlotTable& second = &first == &slots ? rehash_old : slots;
        SlotNode* node = first.FindMixed(key, mixed);
        return node != nullptr ? node : second.FindMixed(key, mixed);
    }

    [[nodiscard]] SlotNode* FindLocked(std::string_view key) const noexcept {
        return FindLocked(
            PrehashedStringView{key, TransparentStringHash{}(key)});
    }

    [[nodiscard]] bool NeedsIncrementalGrowLocked() const noexcept {
        const size_t buckets = slots.bucket_count();
        return buckets >= kMinIncrementalBucketCount &&
               (slots.size() + 1) * kLoadDenom >=
                   buckets * static_cast<size_t>(grow_load_num);
    }

    [[nodiscard]] bool NeedsIncrementalShrinkLocked() const noexcept {
        static_assert(
            kShrinkMinBucketCount >= kMinIncrementalBucketCount,
            "Shrink floor must stay at or above the incremental threshold");
        const size_t buckets = slots.bucket_count();
        return buckets > kShrinkMinBucketCount &&
               slots.size() * kLoadDenom <
                   buckets * static_cast<size_t>(shrink_load_num);
    }

    [[nodiscard]] bool ConsumeRehashBackoffLocked() noexcept {
        const uint8_t backoff = rehash_backoff.load(std::memory_order_relaxed);
        if (backoff == 0) [[likely]] {
            return false;
        }
        rehash_backoff.store(static_cast<uint8_t>(backoff - 1),
                             std::memory_order_relaxed);
        return true;
    }

    // Reserve buckets for both live entries and worst-case writes arriving
    // while `MigrateStepLocked` scans empty buckets in `rehash_old`.
    [[nodiscard]] static size_t ShrinkTargetBuckets(
        size_t size, size_t old_buckets) noexcept {
        return SlotTable::NextPowerOfTwo(
            std::max(size * 2, size + old_buckets / kMaxEmptyBucketVisits));
    }

    void MigrateStepLocked(SlotTable& dead) noexcept {
        if (!HasOldTableLocked()) [[likely]] {
            return;
        }
        size_t moved = 0;
        size_t empty_visits = 0;
        const size_t old_cap = rehash_old.bucket_count();
        while (moved < kRehashStep && !rehash_old.empty() &&
               rehash_idx < old_cap) {
            SlotNode*& chain = rehash_old.buckets[rehash_idx];
            if (chain == nullptr) {
                ++rehash_idx;
                if (++empty_visits >= kMaxEmptyBucketVisits) {
                    break;
                }
                continue;
            }
            std::unique_ptr<SlotNode> node(chain);
            chain = node->next.release();
            if (chain == nullptr) {
                ++rehash_idx;
            }
            --rehash_old.count;
            slots.InsertNode(std::move(node));
            ++moved;
        }
        if (rehash_old.empty()) {
            rehash_idx = 0;
            dead = std::move(rehash_old);
        }
    }

    // Allocates `target_buckets` outside `lock`, re-locks, and installs the new
    // table if `accept(next)` holds. Always returns with `lock` held.
    template <typename AcceptFn>
    void PrepareIncrementalRehashLocked(
        std::unique_lock<std::shared_mutex>& lock, size_t target_buckets,
        SlotTable& dead_next, AcceptFn&& accept) noexcept {
        if (HasOldTableLocked() ||
            rehash_preparing.load(std::memory_order_acquire) ||
            ConsumeRehashBackoffLocked()) {
            return;
        }
        // Only exclusive lock holders transition `rehash_preparing`
        // false->true.
        rehash_preparing.store(true, std::memory_order_relaxed);
        struct PreparingGuard {
            std::atomic<bool>& flag;
            ~PreparingGuard() { flag.store(false, std::memory_order_release); }
        } guard{rehash_preparing};

        lock.unlock();
        SlotTable next;
        bool prepared = false;
        try {
            next = SlotTable(target_buckets);
            prepared = true;
        } catch (const std::bad_alloc&) {
            try {
                LOG_EVERY_N(WARNING, 100)
                    << "ObjectRoute incremental rehash skipped after OOM "
                       "(target_buckets="
                    << target_buckets << ")";
            } catch (...) {
            }
        }
        lock.lock();

        if (!prepared) {
            rehash_backoff.store(kOomBackoffOps, std::memory_order_relaxed);
        } else if (!HasOldTableLocked() && accept(next)) {
            rehash_old = std::move(slots);
            rehash_idx = 0;
            slots = std::move(next);
            MigrateStepLocked(dead_next);
        } else {
            dead_next = std::move(next);
        }
    }

    // Sampled non-blocking migration on read paths (1 in 8 migrating reads per
    // thread) to drain read-only stripes without `trywrlock` RFO ping-pong.
    void MaybeMigrateOnRead() noexcept {
        thread_local uint32_t read_migrate_tick = 0;
        if ((++read_migrate_tick & 7u) != 0) {
            return;
        }
        SlotTable dead_old;
        std::unique_lock<std::shared_mutex> ulock(lock, std::try_to_lock);
        if (ulock.owns_lock()) {
            MigrateStepLocked(dead_old);
        }
    }

    [[nodiscard]] std::unique_ptr<SlotNode> EraseNodeLocked(
        const SlotNode* target) noexcept {
        const size_t mixed = SlotTable::MixHash(target->hash);
        if (rehash_old.empty()) [[likely]] {
            if (auto victim = slots.EraseNodeMixed(target, mixed)) {
                return victim;
            }
        } else {
            SlotTable& first =
                rehash_old.size() > slots.size() ? rehash_old : slots;
            SlotTable& second = &first == &slots ? rehash_old : slots;
            if (auto victim = first.EraseNodeMixed(target, mixed)) {
                return victim;
            }
            if (auto victim = second.EraseNodeMixed(target, mixed)) {
                return victim;
            }
        }
        LOG(FATAL) << "SlotHandle::reset could not find slot in stripe";
        return nullptr;
    }

    template <typename Fn>
    void ForEachNodeLocked(Fn&& fn) {
        slots.ForEachNode(fn);
        if (!rehash_old.empty()) {
            rehash_old.ForEachNode(fn);
        }
    }

    template <typename Fn>
    void ForEachNodeLocked(Fn&& fn) const {
        slots.ForEachNode(fn);
        if (!rehash_old.empty()) {
            rehash_old.ForEachNode(fn);
        }
    }
};
#if defined(__GLIBCXX__) && defined(__GLIBC__) && defined(__x86_64__)
static_assert(
    sizeof(Stripe) == 128,
    "Stripe must stay packed in two cache lines (128B) on glibc/libstdc++ x64");
#endif

// A counted hold on a slot. A slot that holds no object stays in the route's
// map while any handle holds it, so a holder can still lock it; the release of
// the last such handle drops it. A handle is only made under the slot's stripe
// lock, so a release holding that lock exclusively knows no new holder can
// appear. The route owns its slots, so a handle must not outlive it.
class SlotHandle {
   public:
    SlotHandle() = default;
    SlotHandle(Stripe& stripe, SlotNode& node) noexcept
        : stripe_(&stripe), node_(&node) {
        node.slot.state_.fetch_add(1, std::memory_order_relaxed);
    }
    SlotHandle(SlotHandle&& other) noexcept
        : stripe_(std::exchange(other.stripe_, nullptr)),
          node_(std::exchange(other.node_, nullptr)) {}
    SlotHandle(const SlotHandle&) = delete;
    SlotHandle& operator=(const SlotHandle&) = delete;
    SlotHandle& operator=(SlotHandle&&) = delete;
    ~SlotHandle() { reset(); }

    KeySlot* get() const noexcept {
        return node_ == nullptr ? nullptr : &node_->slot;
    }
    KeySlot& operator*() const noexcept { return node_->slot; }
    KeySlot* operator->() const noexcept { return &node_->slot; }
    explicit operator bool() const noexcept { return node_ != nullptr; }

    // Lets go of the slot, and drops it from the map when this was its last
    // handle and it holds no object. That takes the stripe lock and destroys
    // the slot, so the holder lets go only once it holds neither the slot's
    // lock nor a stripe lock.
    void reset() noexcept;

   private:
    Stripe* stripe_ = nullptr;
    SlotNode* node_ = nullptr;
};

inline void SlotHandle::reset() noexcept {
    if (node_ == nullptr) {
        return;
    }
    Stripe* const stripe = std::exchange(stripe_, nullptr);
    SlotNode* const node = std::exchange(node_, nullptr);
    KeySlot* const slot = &node->slot;
    // Anything but a sole holder of an empty slot only counts down. The
    // compare-exchange decides on the value it replaces, so an object
    // published or torn down by another holder meanwhile is not missed.
    uint32_t state = slot->state_.load(std::memory_order_relaxed);
    while (state != 1) {
        if (slot->state_.compare_exchange_weak(state, state - 1,
                                               std::memory_order_release,
                                               std::memory_order_relaxed)) {
            return;
        }
    }
    // This handle is the last and the slot is empty. Under the exclusive
    // stripe lock no new holder can appear, and one that joined while this
    // waited is seen in the count, so the slot goes only if it is still the
    // last. Until then this handle keeps it alive. The acquire orders the
    // other holders' accesses before the slot is destroyed.
    // Declared before `lock` so the erased node and any retired or unused
    // bucket arrays are freed after `lock` is released.
    std::unique_ptr<SlotNode> erased_node;
    SlotTable dead_old;
    SlotTable dead_next;
    std::unique_lock<std::shared_mutex> lock(stripe->lock);
    if (slot->state_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        erased_node = stripe->EraseNodeLocked(node);
        stripe->MigrateStepLocked(dead_old);
        // erase() never gives bucket memory back, so a stripe that once held
        // far more slots than it does now would keep its high-water buckets
        // for good. Reclaim empty tables > 16 buckets directly (avoiding
        // 0 <-> 1 churn at 16 buckets), or shrink larger sparse tables
        // incrementally with out-of-lock bucket allocation.
        if (!stripe->HasOldTableLocked()) {
            if (stripe->slots.empty()) {
                if (stripe->slots.bucket_count() > 16) {
                    dead_next = std::move(stripe->slots);
                }
            } else if (stripe->NeedsIncrementalShrinkLocked()) {
                const size_t target = Stripe::ShrinkTargetBuckets(
                    stripe->slots.size(), stripe->slots.bucket_count());
                if (target < stripe->slots.bucket_count()) {
                    stripe->PrepareIncrementalRehashLocked(
                        lock, target, dead_next, [&](const SlotTable& next) {
                            return stripe->NeedsIncrementalShrinkLocked() &&
                                   !stripe->slots.empty() &&
                                   next.bucket_count() <
                                       stripe->slots.bucket_count() &&
                                   next.bucket_count() >=
                                       Stripe::ShrinkTargetBuckets(
                                           stripe->slots.size(),
                                           stripe->slots.bucket_count());
                        });
                }
            }
        }
    }
}

// Called by the route as a guard it handed out is released, with the slot
// locked: what the owner keeps about the key is settled there, so the code
// that changed the key need not do it. Read releases are reported only to a
// route built to report them, since every read pays for the call.
class RouteObserver {
   public:
    // Runs inside Guard::TearDown while the object's record is still alive.
    virtual void OnBeforeTearDown(const WriteGuard& /*guard*/) {}
    virtual void OnWriteRelease(const WriteGuard& guard) = 0;
    virtual void OnReadRelease(const ReadGuard& /*guard*/) {}

   protected:
    ~RouteObserver() = default;
};

// Holds one key, read or write, for the caller's scope. Only the route makes
// one. A write guard may hold a key with no object (see
// ObjectRoute::WriteKey); a read guard always holds an object.
//
// A guard holds its slot with a SlotHandle, so the slot outlives its lock. It
// moves but does not assign, since assigning would drop one key's lock while
// taking another's.
template <LockMode kMode>
class Guard {
    static constexpr bool kWrite = kMode == LockMode::kWrite;
    using Lock = SlotLock<kMode>;
    // A read guard reaches its route only through const members.
    using Route = std::conditional_t<kWrite, ObjectRoute, const ObjectRoute>;

   public:
    using Metadata =
        std::conditional_t<kWrite, ObjectMetadata, const ObjectMetadata>;
    using State = std::conditional_t<kWrite, ObjectState, const ObjectState>;

    Guard(Guard&& other) noexcept
        : route_(std::exchange(other.route_, nullptr)),
          slot_(std::move(other.slot_)),
          lock_(std::move(other.lock_)),
          handed_out_(other.handed_out_) {}
    Guard(const Guard&) = delete;
    Guard& operator=(const Guard&) = delete;
    Guard& operator=(Guard&&) = delete;
    ~Guard();

    const std::string& key() const { return slot_->key(); }
    [[nodiscard]] bool BelongsTo(const ObjectRoute& route) const noexcept {
        return route_ == &route;
    }

    // Whether the key holds an object.
    bool has_object() const { return slot_->record_.has_value(); }

    // The rest require has_object().
    Generation generation() const { return record().generation; }
    ObjectRef ref() const { return {key(), generation()}; }
    Metadata& metadata() const { return record().metadata; }
    State& state() const { return record().state; }

    // Publishes an object under this key, which must hold none: builds its
    // metadata in place from `metadata_args`, ObjectMetadata's constructor
    // arguments, and wires its group membership and the group's shared lease;
    // the state starts empty. Returns the new publication's generation.
    //
    // A caller bug aborts in every build rather than corrupt the route: a key
    // that already holds an object, whose group membership and count the new
    // one would strand.
    //
    // Nobody else can reach the object until the guard is released, so the
    // caller finishes setting it up through metadata() and state().
    template <typename... Args>
    Generation Publish(Args&&... metadata_args) const
        requires kWrite;

    // Ends the publication this guard holds: drops its group membership and
    // the record. The caller gives back whatever hangs off the object first,
    // under this same guard. A later Publish on the guard starts a new
    // publication of the key with nothing in between. A key that holds no
    // object aborts in every build.
    void TearDown() const
        requires kWrite;

    // The owner's per-slot state and the slot its lists link, for the
    // route's owner only.
    SlotOwnerState& owner_state() const
        requires kWrite
    {
        return slot_->owner_;
    }
    KeySlot& slot() const { return *slot_; }

   private:
    friend class ObjectRoute;

    Guard(Route* route, SlotHandle slot) NO_THREAD_SAFETY_ANALYSIS
        : route_(route),
          slot_(std::move(slot)),
          lock_(slot_->mutex_) {}

    Guard(Route* route, SlotHandle slot,
          std::try_to_lock_t) NO_THREAD_SAFETY_ANALYSIS
        : route_(route),
          slot_(std::move(slot)),
          lock_(slot_->mutex_, std::try_to_lock) {}

    // Marks the guard as handed to a caller, so its release is reported to
    // the observer; one the route takes and drops itself, finding the key
    // empty or on another publication, is not.
    Guard&& HandOut() && {
        handed_out_ = true;
        return std::move(*this);
    }

    KeySlot::Record& record() const {
        assert(slot_->record_.has_value());
        return *slot_->record_;
    }

    Route* route_;
    // Declared before the lock so it is destroyed after it.
    SlotHandle slot_;
    Lock lock_;
    bool handed_out_ = false;
};

class ObjectRoute {
   public:
    // Partitioning slots across 1024 cacheline-aligned stripes spreads lock
    // contention across concurrent reads/writes and keeps each stripe's table
    // small; once a stripe grows past kMinIncrementalBucketCount it also
    // rehashes incrementally with staggered per-stripe thresholds.
    static constexpr size_t kStripeCount = 1024;
    static_assert(kStripeCount >= 2 && (kStripeCount & (kStripeCount - 1)) == 0,
                  "kStripeCount must be a power of two >= 2");

    // `observer`, when set, outlives the route; it hears of read releases
    // only when `report_reads` is set.
    explicit ObjectRoute(RouteObserver* observer = nullptr,
                         bool report_reads = false)
        : observer_(observer),
          report_reads_(observer != nullptr && report_reads) {
        constexpr size_t kGrowSpread =
            Stripe::kGrowLoadNumMax - Stripe::kGrowLoadNumMin;
        constexpr size_t kShrinkSpread =
            Stripe::kShrinkLoadNumMax - Stripe::kShrinkLoadNumMin;
        constexpr int kStripeBits = std::countr_zero(kStripeCount);
        auto reverse_stripe_bits = [](size_t x) noexcept {
            size_t r = 0;
            for (int b = 0; b < kStripeBits; ++b) {
                r = (r << 1) | (x & 1u);
                x >>= 1;
            }
            return r;
        };
        for (size_t i = 0; i < kStripeCount; ++i) {
            const size_t rank = reverse_stripe_bits(i);
            stripes_[i].grow_load_num = static_cast<uint16_t>(
                Stripe::kGrowLoadNumMin +
                (rank * kGrowSpread) / (kStripeCount - 1));
            stripes_[i].shrink_load_num = static_cast<uint16_t>(
                Stripe::kShrinkLoadNumMin +
                (rank * kShrinkSpread) / (kStripeCount - 1));
        }
    }
    ObjectRoute(const ObjectRoute&) = delete;
    ObjectRoute& operator=(const ObjectRoute&) = delete;

    // Guards and cursors point into the route, so none may outlive it: the
    // owner keeps the route alive for as long as it hands them out (a tenant's
    // route through the registry's shared_ptr to the tenant). Debug builds
    // abort when a route is destroyed under a guard or a cursor.
    ~ObjectRoute();

    // The object under `key`, held shared; nullopt when the key holds none.
    [[nodiscard]] std::optional<ReadGuard> Read(std::string_view key) const {
        return Acquire<LockMode::kRead>(*this, key, std::nullopt);
    }
    // The same, only while `ref` is still the key's current publication.
    [[nodiscard]] std::optional<ReadGuard> Read(const ObjectRef& ref) const {
        return Acquire<LockMode::kRead>(*this, ref.key, ref.generation);
    }

    // Visits each present key in `keys` under its shared key lock, grouping
    // larger batches by stripe so each stripe lock is taken once instead of
    // once per key. `on_hit(size_t index, const ObjectMetadata&)` runs under
    // the key's shared lock (and possibly its stripe's shared lock), so it
    // must not reach any route or block on locks ordered before a stripe/slot
    // lock. Missing keys are skipped.
    template <typename OnHit>
    void BatchRead(std::span<const std::string> keys, OnHit&& on_hit) const;

    // The object under `key`, held exclusively; nullopt when it holds none.
    [[nodiscard]] std::optional<WriteGuard> Write(std::string_view key) {
        return Acquire<LockMode::kWrite>(*this, key, std::nullopt);
    }
    // Nonblocking key-lock admission for background range eviction. Finding
    // the slot still takes its stripe lock; no key lock is waited on.
    [[nodiscard]] std::optional<WriteGuard> TryWrite(std::string_view key) {
        SlotHandle slot = FindSlot(key);
        if (!slot) return std::nullopt;
        WriteGuard guard(this, std::move(slot), std::try_to_lock);
        if (!guard.lock_.owns_lock() || !guard.has_object())
            return std::nullopt;
        return std::optional<WriteGuard>(std::move(guard).HandOut());
    }
    // The same, only while `ref` is still the key's current publication.
    [[nodiscard]] std::optional<WriteGuard> Write(const ObjectRef& ref) {
        return Acquire<LockMode::kWrite>(*this, ref.key, ref.generation);
    }
    // The key held exclusively whether or not it holds an object, so the
    // caller can publish one.
    [[nodiscard]] WriteGuard WriteKey(std::string_view key);

    // Whether `key` holds an object right now. It takes the key's lock, so a
    // caller already holding that key must not ask.
    [[nodiscard]] bool Contains(std::string_view key) const {
        return Read(key).has_value();
    }

    [[nodiscard]] size_t ObjectCount() const {
        return object_count_.load(std::memory_order_relaxed);
    }

    // True when the route holds no object and no group membership.
    [[nodiscard]] bool Empty() const {
        return ObjectCount() == 0 && groups_.Empty();
    }

    template <LockMode kMode>
    class Cursor;

    // A cursor over every object, each visited under its own key's read or
    // write lock:
    //
    //     for (auto object : route.ReadCursor()) { ... object.metadata() ... }
    //
    // Each object is visited at most once, and the cursor moves one stripe at
    // a time rather than reading one point in time: an object published or
    // torn down meanwhile may or may not be seen. A write cursor may change an
    // object's metadata and state but not publish or tear down, and it does
    // not run the observer, so it must not start or finish in-flight work,
    // and the owner hears of nothing else it changes either.
    //
    // The cursor holds a stripe lock across the loop body, so the body must
    // not reach this route or another one (debug builds assert it), nor block
    // on a lock whose holder may be waiting on a route. One that acts after
    // the cursor keeps `ref()` and goes through Write(ref).
    [[nodiscard]] Cursor<LockMode::kRead> ReadCursor() const;
    [[nodiscard]] Cursor<LockMode::kWrite> WriteCursor();

    // The member keys of one group, as a snapshot to resolve again: a key in
    // it may hold a different object by the time the caller reads it, or none.
    [[nodiscard]] std::vector<std::string> GroupMembers(
        std::string_view group_id) const {
        return groups_.Members(group_id);
    }

    // Rebuilds group membership and the group leases from object metadata,
    // for the snapshot and standby restore paths. The first pass takes the
    // latest restored deadline per group, so a grouped object is not left on a
    // zero-deadline lease that post-restore cleanup would drop; the second
    // registers membership and points every grouped object at its group's
    // shared lease.
    void RebuildGroupState();

   private:
    template <LockMode>
    friend class Guard;
    friend struct test::ObjectRouteTestPeer;

    static_assert((kStripeCount & (kStripeCount - 1)) == 0,
                  "kStripeCount must be a power of two");

    [[nodiscard]] static constexpr size_t StripeIndexFromHash(
        size_t hash) noexcept {
        return hash & (kStripeCount - 1);
    }
    [[nodiscard]] static size_t StripeIndex(std::string_view key) {
        return StripeIndexFromHash(TransparentStringHash{}(key));
    }
    [[nodiscard]] Stripe& StripeOf(std::string_view key) const {
        return stripes_[StripeIndex(key)];
    }

    struct DeferredRead {
        size_t index;
        SlotHandle slot;
    };
    struct HashedKeyIndex {
        uint32_t index;
        size_t hash;
    };

    // Probes one key while `stripe.lock` is held shared. Uncontended hits skip
    // SlotHandle refcount atomics; contended slots are appended to `deferred`
    // and resolved after releasing the stripe lock to preserve lock order.
    template <typename OnHit>
    static void ReadKeyInLockedStripe(Stripe& stripe, size_t index,
                                      PrehashedStringView key,
                                      std::vector<DeferredRead>& deferred,
                                      OnHit& on_hit);

    template <typename OnHit>
    static void ResolveDeferredReads(std::vector<DeferredRead>& deferred,
                                     OnHit& on_hit);

    template <typename OnHit>
    void BatchReadDirect(std::span<const std::string> keys,
                         OnHit& on_hit) const;

    template <typename OnHit>
    void BatchReadGrouped(std::span<const std::string> keys,
                          OnHit& on_hit) const;

    // The key locked in `kMode` on `route`, handed out only while it holds an
    // object and, given a `generation`, only while that is the current
    // publication. A read takes the route const, a write takes it mutable.
    template <LockMode kMode>
    [[nodiscard]] static std::optional<Guard<kMode>> Acquire(
        typename Guard<kMode>::Route& route, std::string_view key,
        std::optional<Generation> generation);

    // A handle on `key`'s slot; empty when the route has none.
    [[nodiscard]] SlotHandle FindSlot(std::string_view key) const;
    [[nodiscard]] SlotHandle FindOrCreateSlot(std::string_view key);

    template <typename... Args>
    Generation PublishLocked(KeySlot& slot, Args&&... metadata_args);
    void TearDownLocked(KeySlot& slot);

    // How many stripe locks this thread holds for a cursor. A route access
    // made while one is held is the cursor's loop body reaching a route, which
    // can deadlock against a writer that holds a slot and waits on a stripe.
    static inline thread_local int cursor_stripes_ = 0;
    static void AssertNotInCursor() {
        assert(cursor_stripes_ == 0 &&
               "route access from inside an object cursor");
    }

    RouteObserver* const observer_;
    const bool report_reads_;
    std::atomic<Generation> next_generation_{1};
    std::atomic<size_t> object_count_{0};
    // How many cursors are open on the route, counted in debug builds only
    // so that the destructor can catch one. It exists in every build, so the
    // route's layout does not depend on NDEBUG.
    mutable std::atomic<uint32_t> live_cursors_{0};
    mutable std::array<Stripe, kStripeCount> stripes_;
    // Group membership and the one shared Lease per group.
    GroupIndex groups_;
};

// --- Guard ------------------------------------------------------------------

template <LockMode kMode>
Guard<kMode>::~Guard() {
    if (route_ == nullptr) {
        return;  // moved from
    }
    if constexpr (kWrite) {
        if (handed_out_ && route_->observer_ != nullptr) {
            route_->observer_->OnWriteRelease(*this);
        }
    } else {
        if (handed_out_ && route_->report_reads_) {
            route_->observer_->OnReadRelease(*this);
        }
    }
    // The lock goes first, then the handle, whose release drops the slot if
    // it is the last and the key holds no object.
}

template <LockMode kMode>
template <typename... Args>
Generation Guard<kMode>::Publish(Args&&... metadata_args) const
    requires kWrite
{
    if (has_object()) {
        LOG(FATAL) << "Publish on key " << key()
                   << ", which already holds an object";
    }
    return route_->PublishLocked(*slot_, std::forward<Args>(metadata_args)...);
}

template <LockMode kMode>
void Guard<kMode>::TearDown() const
    requires kWrite
{
    if (!has_object()) {
        LOG(FATAL) << "TearDown on key " << key() << ", which holds no object";
    }
    if (handed_out_ && route_->observer_ != nullptr) {
        route_->observer_->OnBeforeTearDown(*this);
    }
    route_->TearDownLocked(*slot_);
}

// --- ObjectRoute::Cursor ----------------------------------------------------

// The single-pass cursor behind ReadCursor() and WriteCursor(). It owns
// the locks of the position it stands on, so it neither copies nor moves,
// and leaving the loop early releases them.
//
// While it holds a stripe the cursor only tries a slot's lock: a slot
// busy elsewhere is set aside and visited after the stripes, under a lock
// it waits for.
template <LockMode kMode>
class ObjectRoute::Cursor {
    static constexpr bool kWrite = kMode == LockMode::kWrite;
    using Lock = SlotLock<kMode>;

   public:
    // The object a position stands on, valid until the cursor advances.
    class Object {
       public:
        using Metadata = typename Guard<kMode>::Metadata;
        using State = typename Guard<kMode>::State;

        const std::string& key() const { return slot_.key(); }
        [[nodiscard]] bool BelongsTo(const ObjectRoute& route) const noexcept {
            return route_ == &route;
        }
        Generation generation() const { return slot_.record_->generation; }
        ObjectRef ref() const { return {key(), generation()}; }
        Metadata& metadata() const { return slot_.record_->metadata; }
        State& state() const { return slot_.record_->state; }
        // The owner's per-slot state, for the route's owner only.
        SlotOwnerState& owner_state() const
            requires kWrite
        {
            return slot_.owner_;
        }

       private:
        friend class Cursor;
        Object(const ObjectRoute* route, KeySlot& slot)
            : route_(route), slot_(slot) {}
        const ObjectRoute* route_;
        KeySlot& slot_;
    };

    struct Sentinel {};

    class Iterator {
       public:
        Object operator*() const {
            return Object(&cursor_->route_, *cursor_->current_);
        }
        Iterator& operator++() {
            cursor_->Advance();
            return *this;
        }
        bool operator!=(Sentinel) const { return cursor_->current_ != nullptr; }

       private:
        friend class Cursor;
        explicit Iterator(Cursor* cursor) : cursor_(cursor) {}
        Cursor* cursor_;
    };

    Cursor(const Cursor&) = delete;
    Cursor& operator=(const Cursor&) = delete;
    ~Cursor() {
        AssertInFlightUnchanged();
        UnlockSlot();
        UnlockStripe();
        // Done with the route before the count says so.
        deferred_.clear();
#ifndef NDEBUG
        route_.live_cursors_.fetch_sub(1, std::memory_order_relaxed);
#endif
    }

    Iterator begin() { return Iterator(this); }
    Sentinel end() const { return {}; }

   private:
    friend class ObjectRoute;

    explicit Cursor(const ObjectRoute& route) : route_(route) {
#ifndef NDEBUG
        route_.live_cursors_.fetch_add(1, std::memory_order_relaxed);
#endif
        Settle();
    }

    void Advance() {
        AssertInFlightUnchanged();
        UnlockSlot();
        Settle();
    }

    // Moves to the next object not yet passed whose lock it obtains, or to
    // the end. The position is always past the slot stood on, so this
    // resumes from it whichever phase the cursor is in.
    void Settle() NO_THREAD_SAFETY_ANALYSIS {
        for (; stripe_ < kStripeCount; ++stripe_) {
            Stripe& stripe = route_.stripes_[stripe_];
            if (!stripe_lock_.owns_lock()) {
                AssertNotInCursor();
                stripe_lock_ = std::shared_lock<std::shared_mutex>(stripe.lock);
                ++cursor_stripes_;
                in_old_map_ = false;
                bucket_idx_ = 0;
                node_ = nullptr;
            }
            while (true) {
                const SlotTable& current_map =
                    in_old_map_ ? stripe.rehash_old : stripe.slots;
                const size_t cap = current_map.bucket_count();
                while (true) {
                    while (node_ == nullptr && bucket_idx_ < cap) {
                        node_ = current_map.buckets[bucket_idx_++];
                    }
                    if (node_ == nullptr) {
                        break;
                    }
                    SlotNode* cur_node = node_;
                    node_ = node_->next.get();
                    KeySlot& slot = cur_node->slot;
                    Lock lock(slot.mutex_, std::try_to_lock);
                    if (!lock.owns_lock()) {
                        deferred_.emplace_back(stripe, *cur_node);
                        continue;
                    }
                    if (slot.record_.has_value()) {
                        Stand(slot, std::move(lock));
                        return;
                    }
                }
                if (!in_old_map_ && !stripe.rehash_old.empty()) [[unlikely]] {
                    in_old_map_ = true;
                    bucket_idx_ = stripe.rehash_idx;
                    node_ = nullptr;
                    continue;
                }
                break;
            }
            UnlockStripe();
        }
        while (deferred_pos_ < deferred_.size()) {
            KeySlot& slot = *deferred_[deferred_pos_++];
            Lock lock(slot.mutex_);
            if (slot.record_.has_value()) {
                Stand(slot, std::move(lock));
                return;
            }
        }
        // No lock is held any more, so these releases may drop empty slots.
        deferred_.clear();
        current_ = nullptr;
    }

    // A write cursor does not run the observer, so the loop body must leave
    // the in-flight work of the object it stands on as it found it, whether
    // the cursor then advances or the loop is left early.
    void AssertInFlightUnchanged() const {
        assert((!kWrite || current_ == nullptr ||
                current_->record_->state.HasWorkInFlight() ==
                    visited_in_flight_) &&
               "a write cursor's loop body changed in-flight work");
    }

    void Stand(KeySlot& slot, Lock lock) {
        slot_lock_ = std::move(lock);
        current_ = &slot;
        visited_in_flight_ = slot.record_->state.HasWorkInFlight();
    }

    void UnlockSlot() {
        if (slot_lock_.owns_lock()) {
            slot_lock_.unlock();
        }
    }

    void UnlockStripe() {
        if (stripe_lock_.owns_lock()) {
            stripe_lock_.unlock();
            --cursor_stripes_;
        }
    }

    const ObjectRoute& route_;
    size_t stripe_ = 0;
    std::shared_lock<std::shared_mutex> stripe_lock_;
    // The next bucket/node to try in the stripe held.
    size_t bucket_idx_ = 0;
    SlotNode* node_ = nullptr;
    // Whether the cursor is currently walking `stripe.rehash_old`.
    bool in_old_map_ = false;
    // Slots that were busy when the cursor passed their stripe; the handles
    // keep them in the map until the cursor has visited them all.
    std::vector<SlotHandle> deferred_;
    size_t deferred_pos_ = 0;
    Lock slot_lock_;
    KeySlot* current_ = nullptr;
    // Whether the object stood on carried in-flight work when reached.
    bool visited_in_flight_ = false;
};

// --- ObjectRoute ------------------------------------------------------------

inline ObjectRoute::~ObjectRoute() {
#ifndef NDEBUG
    // A route goes only with its owner, once nothing reaches it any more, so a
    // holder left here is a caller bug, which debug builds catch: an open
    // cursor by the count, and a guard by its slot. A slot with no holder and
    // no object is already gone, so the walk covers the objects plus the slots
    // someone still holds. A holder lets go before its owner lets go of the
    // route, so relaxed loads see every release.
    if (live_cursors_.load(std::memory_order_relaxed) != 0) {
        LOG(FATAL) << "ObjectRoute destroyed under an open cursor";
    }
    for (const Stripe& stripe : stripes_) {
        stripe.ForEachNodeLocked([](const SlotNode& node) {
            if ((node.slot.state_.load(std::memory_order_relaxed) &
                 ~KeySlot::kOccupied) != 0) {
                LOG(FATAL) << "ObjectRoute destroyed while key " << node.key
                           << " is still held";
            }
        });
    }
#endif
}

inline SlotHandle ObjectRoute::FindSlot(std::string_view key) const {
    AssertNotInCursor();
    const size_t hash = TransparentStringHash{}(key);
    Stripe& stripe = stripes_[StripeIndexFromHash(hash)];
    bool has_old = false;
    SlotHandle handle = [&]() {
        std::shared_lock<std::shared_mutex> lock(stripe.lock);
        has_old = stripe.HasOldTableLocked();
        SlotNode* node = stripe.FindLocked(PrehashedStringView{key, hash});
        return node == nullptr ? SlotHandle() : SlotHandle(stripe, *node);
    }();
    if (has_old) [[unlikely]] {
        stripe.MaybeMigrateOnRead();
    }
    return handle;
}

inline SlotHandle ObjectRoute::FindOrCreateSlot(std::string_view key) {
    AssertNotInCursor();
    const size_t hash = TransparentStringHash{}(key);
    Stripe& stripe = stripes_[StripeIndexFromHash(hash)];
    const PrehashedStringView prehashed{key, hash};
    bool has_old = false;
    {
        std::shared_lock<std::shared_mutex> lock(stripe.lock);
        has_old = stripe.HasOldTableLocked();
        if (SlotNode* node = stripe.FindLocked(prehashed)) {
            SlotHandle handle(stripe, *node);
            lock.unlock();
            if (has_old) [[unlikely]] {
                stripe.MaybeMigrateOnRead();
            }
            return handle;
        }
    }

    // Declared before `lock` so any retired or unused bucket arrays are freed
    // after `lock` is released.
    SlotTable dead_old;
    SlotTable dead_next;
    SlotTable dead_sync;
    std::unique_lock<std::shared_mutex> lock(stripe.lock);
    stripe.MigrateStepLocked(dead_old);
    if (SlotNode* node = stripe.FindLocked(prehashed)) {
        return SlotHandle(stripe, *node);
    }

    if (!stripe.HasOldTableLocked() && stripe.NeedsIncrementalGrowLocked()) {
        const size_t target = SlotTable::NextPowerOfTwo(std::max<size_t>(
            stripe.slots.bucket_count() * 2, stripe.slots.size() * 2 + 1));
        stripe.PrepareIncrementalRehashLocked(
            lock, target, dead_next, [&](const SlotTable& next) {
                return stripe.NeedsIncrementalGrowLocked() &&
                       next.bucket_count() > stripe.slots.bucket_count() &&
                       next.bucket_count() >= stripe.slots.size();
            });
        // Check again after releasing and re-acquiring `lock`.
        if (SlotNode* node = stripe.FindLocked(prehashed)) {
            return SlotHandle(stripe, *node);
        }
    }

    // Below kMinIncrementalBucketCount, synchronous rehash touches <1024
    // cached-hash nodes (~few us) and frees the old bucket array outside
    // `lock`. Stagger >= 256-bucket synchronous grows with `grow_load_num` too.
    const size_t cur_buckets = stripe.slots.bucket_count();
    if (!stripe.HasOldTableLocked() && cur_buckets > 0 &&
        cur_buckets < Stripe::kMinIncrementalBucketCount) {
        const bool need_sync_grow =
            cur_buckets >= 256
                ? (stripe.slots.size() + 1) * Stripe::kLoadDenom >=
                      cur_buckets * static_cast<size_t>(stripe.grow_load_num)
                : (stripe.slots.size() + 1 > cur_buckets);
        if (need_sync_grow) {
            stripe.slots.RehashSync(
                std::max<size_t>(cur_buckets * 2, stripe.slots.size() * 2),
                dead_sync);
        }
    }

    SlotNode& created_node = stripe.slots.EmplaceUnique(key, hash);
    return SlotHandle(stripe, created_node);
}

template <LockMode kMode>
std::optional<Guard<kMode>> ObjectRoute::Acquire(
    typename Guard<kMode>::Route& route, std::string_view key,
    std::optional<Generation> generation) {
    SlotHandle slot = route.FindSlot(key);
    if (!slot) {
        return std::nullopt;
    }
    Guard<kMode> guard(&route, std::move(slot));
    if (!guard.has_object() ||
        (generation.has_value() && guard.generation() != *generation)) {
        return std::nullopt;
    }
    return std::optional<Guard<kMode>>(std::move(guard).HandOut());
}

inline WriteGuard ObjectRoute::WriteKey(std::string_view key) {
    return WriteGuard(this, FindOrCreateSlot(key)).HandOut();
}

template <typename OnHit>
void ObjectRoute::ReadKeyInLockedStripe(Stripe& stripe, size_t index,
                                        PrehashedStringView key,
                                        std::vector<DeferredRead>& deferred,
                                        OnHit& on_hit) {
    SlotNode* node = stripe.FindLocked(key);
    if (node == nullptr) {
        return;
    }
    KeySlot* slot = &node->slot;
    std::shared_lock<std::shared_mutex> slot_lock(slot->mutex_,
                                                  std::try_to_lock);
    if (!slot_lock.owns_lock()) [[unlikely]] {
        deferred.push_back({index, SlotHandle(stripe, *node)});
        return;
    }
    if (slot->record_.has_value()) {
        on_hit(index, slot->record_->metadata);
    }
}

template <typename OnHit>
void ObjectRoute::ResolveDeferredReads(std::vector<DeferredRead>& deferred,
                                       OnHit& on_hit) {
    for (DeferredRead& item : deferred) {
        KeySlot& slot = *item.slot;
        std::shared_lock<std::shared_mutex> slot_lock(slot.mutex_);
        if (slot.record_.has_value()) {
            on_hit(item.index, slot.record_->metadata);
        }
    }
    deferred.clear();
}

template <typename OnHit>
void ObjectRoute::BatchReadDirect(std::span<const std::string> keys,
                                  OnHit& on_hit) const {
    std::vector<DeferredRead> deferred;
    for (size_t i = 0; i < keys.size(); ++i) {
        const size_t hash = TransparentStringHash{}(keys[i]);
        Stripe& stripe = stripes_[StripeIndexFromHash(hash)];
        bool has_old = false;
        {
            std::shared_lock<std::shared_mutex> stripe_lock(stripe.lock);
            has_old = stripe.HasOldTableLocked();
            ReadKeyInLockedStripe(stripe, i, PrehashedStringView{keys[i], hash},
                                  deferred, on_hit);
        }
        if (has_old) [[unlikely]] {
            stripe.MaybeMigrateOnRead();
        }
    }
    if (!deferred.empty()) [[unlikely]] {
        ResolveDeferredReads(deferred, on_hit);
    }
}

template <typename OnHit>
void ObjectRoute::BatchReadGrouped(std::span<const std::string> keys,
                                   OnHit& on_hit) const {
    struct Scratch {
        std::vector<size_t> hashes;
        std::vector<HashedKeyIndex> grouped;
    };
    thread_local Scratch scratch;

    const size_t n = keys.size();
    scratch.hashes.resize(n);
    scratch.grouped.resize(n);

    // 1. Hash each key once and count how many fall into each stripe.
    std::array<uint32_t, kStripeCount> counts{};
    for (size_t i = 0; i < n; ++i) {
        const size_t hash = TransparentStringHash{}(keys[i]);
        scratch.hashes[i] = hash;
        ++counts[StripeIndexFromHash(hash)];
    }

    // 2. Prefix-sum stripe ranges and scatter (index, hash) into stripe order.
    std::array<uint32_t, kStripeCount> offsets;
    std::array<uint32_t, kStripeCount> write_pos;
    uint32_t running = 0;
    for (size_t s = 0; s < kStripeCount; ++s) {
        offsets[s] = running;
        write_pos[s] = running;
        running += counts[s];
    }
    for (size_t i = 0; i < n; ++i) {
        const size_t hash = scratch.hashes[i];
        scratch.grouped[write_pos[StripeIndexFromHash(hash)]++] = {
            static_cast<uint32_t>(i), hash};
    }

    // 3. Sweep stripes from a rotating start so concurrent readers do not
    //    lockstep onto the same stripe mutex cache lines.
    static std::atomic<size_t> next_start_stripe{0};
    const size_t start_stripe = StripeIndexFromHash(
        next_start_stripe.fetch_add(137, std::memory_order_relaxed));

    std::vector<DeferredRead> deferred;
    for (size_t step = 0; step < kStripeCount; ++step) {
        const size_t s = StripeIndexFromHash(start_stripe + step);
        if (counts[s] == 0) {
            continue;
        }
        Stripe& stripe = stripes_[s];
        bool has_old = false;
        {
            std::shared_lock<std::shared_mutex> stripe_lock(stripe.lock);
            has_old = stripe.HasOldTableLocked();
            if (!stripe.EmptyLocked()) {
                const uint32_t begin = offsets[s];
                const uint32_t end = begin + counts[s];
                for (uint32_t pos = begin; pos < end; ++pos) {
                    if (pos + 2 < end) {
                        __builtin_prefetch(
                            &keys[scratch.grouped[pos + 2].index], 0, 1);
                    }
                    const HashedKeyIndex& entry = scratch.grouped[pos];
                    ReadKeyInLockedStripe(
                        stripe, entry.index,
                        PrehashedStringView{keys[entry.index], entry.hash},
                        deferred, on_hit);
                }
            }
        }
        if (has_old) [[unlikely]] {
            stripe.MaybeMigrateOnRead();
        }
    }

    if (!deferred.empty()) [[unlikely]] {
        ResolveDeferredReads(deferred, on_hit);
    }

    // Release scratch after unusually large batches so worker threads do not
    // retain excessive memory indefinitely.
    constexpr size_t kMaxRetainedScratch = 262144;
    if (scratch.grouped.capacity() > kMaxRetainedScratch) {
        std::vector<size_t>().swap(scratch.hashes);
        std::vector<HashedKeyIndex>().swap(scratch.grouped);
    }
}

template <typename OnHit>
void ObjectRoute::BatchRead(std::span<const std::string> keys,
                            OnHit&& on_hit) const {
    AssertNotInCursor();
    if (keys.empty()) {
        return;
    }
    if (report_reads_) {
        for (size_t i = 0; i < keys.size(); ++i) {
            if (auto guard = Read(keys[i])) {
                on_hit(i, guard->metadata());
            }
        }
        return;
    }
    if (object_count_.load(std::memory_order_relaxed) == 0) {
        return;
    }

    constexpr size_t kStripeGroupThreshold = 256;
    if (keys.size() < kStripeGroupThreshold ||
        keys.size() > std::numeric_limits<uint32_t>::max()) {
        BatchReadDirect(keys, on_hit);
    } else {
        BatchReadGrouped(keys, on_hit);
    }
}

template <typename... Args>
Generation ObjectRoute::PublishLocked(KeySlot& slot, Args&&... metadata_args) {
    const Generation generation =
        next_generation_.fetch_add(1, std::memory_order_relaxed);
    ObjectMetadata& metadata =
        slot.record_
            .emplace(generation, slot.key(),
                     std::forward<Args>(metadata_args)...)
            .metadata;
    slot.state_.fetch_or(KeySlot::kOccupied, std::memory_order_relaxed);
    if (!metadata.group_id.empty()) {
        // AddMember returns null only for an empty group_id.
        auto lease = groups_.AddMember(metadata.group_id, slot.key());
        assert(lease != nullptr);
        SpinLocker locker(&metadata.lock);
        metadata.lease_ = std::move(lease);
    }
    object_count_.fetch_add(1, std::memory_order_relaxed);
    return generation;
}

inline void ObjectRoute::TearDownLocked(KeySlot& slot) {
    const std::string& group_id = slot.record_->metadata.group_id;
    if (!group_id.empty()) {
        (void)groups_.RemoveMember(group_id, slot.key());
    }
    slot.record_.reset();
    slot.state_.fetch_and(~KeySlot::kOccupied, std::memory_order_relaxed);
    object_count_.fetch_sub(1, std::memory_order_relaxed);
}

inline ObjectRoute::Cursor<LockMode::kRead> ObjectRoute::ReadCursor() const {
    return Cursor<LockMode::kRead>(*this);
}

inline ObjectRoute::Cursor<LockMode::kWrite> ObjectRoute::WriteCursor() {
    return Cursor<LockMode::kWrite>(*this);
}

inline void ObjectRoute::RebuildGroupState() {
    std::unordered_map<std::string, std::chrono::system_clock::time_point>
        max_deadline_by_group;
    for (auto object : ReadCursor()) {
        const ObjectMetadata& metadata = object.metadata();
        if (!metadata.IsGrouped()) {
            continue;
        }
        const auto deadline = metadata.EvictionDeadline();
        auto [it, inserted] =
            max_deadline_by_group.try_emplace(metadata.group_id, deadline);
        if (!inserted) {
            it->second = std::max(it->second, deadline);
        }
    }
    // The group index is a leaf under a slot lock, so the loop body registers
    // membership itself.
    for (auto object : WriteCursor()) {
        const std::string& group_id = object.metadata().group_id;
        if (group_id.empty()) {
            continue;
        }
        auto lease = groups_.AddMember(group_id, object.key());
        assert(lease != nullptr);
        const auto it = max_deadline_by_group.find(group_id);
        if (it != max_deadline_by_group.end()) {
            lease->ExtendTo(it->second);
        }
        SpinLocker locker(&object.metadata().lock);
        object.metadata().lease_ = std::move(lease);
    }
}

}  // namespace route
}  // namespace mooncake
