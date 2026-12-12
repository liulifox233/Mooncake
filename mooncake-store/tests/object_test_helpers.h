// object_test_helpers.h
//
// Builders shared by the per-object metadata suites.

#pragma once

#include <chrono>
#include <cstddef>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "object_metadata.h"
#include "metadata/object_route.h"

namespace mooncake {
namespace test {

// Publishes a minimal 128 B, replica-less envelope under the key `guard` holds,
// which holds no object, and returns its generation. These suites exercise the
// object model, not replica validity, so nothing here sets a real replica. The
// write time is fixed rather than read from the clock so a suite that ages a
// lease cannot pick up a moving value.
inline route::Generation PublishEnvelope(const route::WriteGuard& guard,
                                         const std::string& group_id = {}) {
    const auto write_time =
        std::chrono::system_clock::time_point(std::chrono::seconds(1));
    return guard.Publish(UUID{1, 2}, write_time, 128, std::vector<Replica>{},
                         std::nullopt, false, ObjectDataType::UNKNOWN,
                         group_id);
}

// Publishes that envelope under `key` and returns its generation, or 0 when
// the key already holds an object (the route never hands out generation 0).
inline route::Generation PublishObject(route::ObjectRoute& route,
                                       const std::string& key,
                                       const std::string& group_id = {}) {
    auto guard = route.WriteKey(key);
    if (guard.has_object()) {
        return 0;
    }
    return PublishEnvelope(guard, group_id);
}

// Reaches beneath the route's public surface: for the route's own suite,
// which counts slots and keeps one referenced, and for fixtures that need a
// restored route's state, such as a group table that starts empty.
struct ObjectRouteTestPeer {
    // Every slot in the stripes, whether or not it holds an object.
    static size_t SlotCount(const route::ObjectRoute& route) {
        size_t count = 0;
        for (const auto& stripe : route.stripes_) {
            std::shared_lock<std::shared_mutex> lock(stripe.lock);
            count += stripe.TotalSizeLocked();
        }
        return count;
    }

    // The stripe `key` is filed in, for tests that need two keys visited in
    // a known order.
    static size_t StripeIndex(std::string_view key) {
        return route::ObjectRoute::StripeIndex(key);
    }

    // The bucket count of one stripe's active (plus migrating) maps.
    static size_t StripeBucketCount(const route::ObjectRoute& route,
                                    size_t stripe_idx) {
        const route::Stripe& stripe = route.stripes_[stripe_idx];
        std::shared_lock<std::shared_mutex> lock(stripe.lock);
        return stripe.TotalBucketCountLocked();
    }

    // Number of entries remaining in a stripe's migrating old map.
    static size_t StripeMigratingCount(const route::ObjectRoute& route,
                                       size_t stripe_idx) {
        const route::Stripe& stripe = route.stripes_[stripe_idx];
        std::shared_lock<std::shared_mutex> lock(stripe.lock);
        return stripe.rehash_old.size();
    }

    // Whether a stripe currently holds a migrating old bucket array.
    static bool StripeHasOldTable(const route::ObjectRoute& route,
                                  size_t stripe_idx) {
        const route::Stripe& stripe = route.stripes_[stripe_idx];
        std::shared_lock<std::shared_mutex> lock(stripe.lock);
        return stripe.HasOldTableLocked();
    }

    // Active (new) table bucket count of a stripe.
    static size_t StripeActiveBucketCount(const route::ObjectRoute& route,
                                          size_t stripe_idx) {
        const route::Stripe& stripe = route.stripes_[stripe_idx];
        std::shared_lock<std::shared_mutex> lock(stripe.lock);
        return stripe.slots.bucket_count();
    }

    // Returns the last key (highest bucket index) currently residing in a
    // stripe's migrating old table, or std::nullopt if none.
    static std::optional<std::string> LastMigratingKey(
        const route::ObjectRoute& route, size_t stripe_idx) {
        const route::Stripe& stripe = route.stripes_[stripe_idx];
        std::shared_lock<std::shared_mutex> lock(stripe.lock);
        std::optional<std::string> found;
        stripe.rehash_old.ForEachNode(
            [&](const route::SlotNode& node) { found = node.key; });
        return found;
    }

    // Whether `key` currently resides in the stripe's migrating old table.
    static bool IsKeyInOldTable(const route::ObjectRoute& route,
                                std::string_view key) {
        const route::Stripe& stripe = route.StripeOf(key);
        const size_t hash = TransparentStringHash{}(key);
        std::shared_lock<std::shared_mutex> lock(stripe.lock);
        return stripe.rehash_old.Find(PrehashedStringView{key, hash}) !=
               nullptr;
    }

    // All keys currently residing in a stripe's migrating old table.
    static std::vector<std::string> MigratingKeys(
        const route::ObjectRoute& route, size_t stripe_idx) {
        const route::Stripe& stripe = route.stripes_[stripe_idx];
        std::shared_lock<std::shared_mutex> lock(stripe.lock);
        std::vector<std::string> keys;
        stripe.rehash_old.ForEachNode(
            [&](const route::SlotNode& node) { keys.push_back(node.key); });
        return keys;
    }

    // Per-stripe growth threshold numerator (out of Stripe::kLoadDenom).
    static uint16_t StripeGrowLoadNum(const route::ObjectRoute& route,
                                      size_t stripe_idx) {
        return route.stripes_[stripe_idx].grow_load_num;
    }

    // Per-stripe shrink threshold numerator (out of Stripe::kLoadDenom).
    static uint16_t StripeShrinkLoadNum(const route::ObjectRoute& route,
                                        size_t stripe_idx) {
        return route.stripes_[stripe_idx].shrink_load_num;
    }

    // A handle on `key`'s slot, empty when the route has none. Holding it
    // keeps an empty slot in the map.
    static route::SlotHandle SlotRef(const route::ObjectRoute& route,
                                     std::string_view key) {
        return route.FindSlot(key);
    }

    // Whether `key`'s lock could be taken exclusively right now; a key the
    // route has no slot for is free.
    static bool KeyLockFree(const route::ObjectRoute& route,
                            std::string_view key) {
        const route::SlotHandle slot = route.FindSlot(key);
        if (!slot) {
            return true;
        }
        std::unique_lock<std::shared_mutex> lock(slot->mutex_,
                                                 std::try_to_lock);
        return lock.owns_lock();
    }

    // `key`'s stripe locked exclusively, as a release that drops a slot holds
    // it.
    static std::unique_lock<std::shared_mutex> LockStripe(
        const route::ObjectRoute& route, std::string_view key) {
        return std::unique_lock<std::shared_mutex>(route.StripeOf(key).lock);
    }

    // A handle on `key`'s slot made under a stripe lock the caller already
    // holds, as a lookup does.
    static route::SlotHandle SlotRefLocked(const route::ObjectRoute& route,
                                           std::string_view key) {
        route::Stripe& stripe = route.StripeOf(key);
        route::SlotNode* node = stripe.FindLocked(key);
        return node == nullptr ? route::SlotHandle()
                               : route::SlotHandle(stripe, *node);
    }

    // Drops every grouped object's membership from the group index, leaving
    // the objects (and the leases their metadata holds) as they are: the
    // state a restore starts from before RebuildGroupState(). The slots are
    // gathered under the stripe locks and locked only after those are let go,
    // since nothing waits for a slot lock while holding a stripe.
    static void DropGroupMemberships(route::ObjectRoute& route) {
        std::vector<route::SlotHandle> slots;
        for (auto& stripe : route.stripes_) {
            std::shared_lock<std::shared_mutex> lock(stripe.lock);
            stripe.ForEachNodeLocked([&](route::SlotNode& node) {
                slots.emplace_back(stripe, node);
            });
        }
        for (const auto& slot : slots) {
            std::unique_lock<std::shared_mutex> lock(slot->mutex_);
            if (!slot->record_.has_value()) {
                continue;
            }
            const std::string& group_id = slot->record_->metadata.group_id;
            if (!group_id.empty()) {
                (void)route.groups_.RemoveMember(group_id, slot->key());
            }
        }
    }
};

}  // namespace test
}  // namespace mooncake
