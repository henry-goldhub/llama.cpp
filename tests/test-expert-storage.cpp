#include "expert-storage.h"

#include <cstdio>
#include <vector>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); return 1; } } while (0)

using namespace ggml_cuda_expert;

int main() {
    constexpr size_t sector = 512;

    // The payload plus the maximum file offset shift and the kernel's tail fit in a slot.
    CHECK(storage_slot_pitch(1, 0, sector) == sector);
    CHECK(storage_slot_pitch(sector, 0, sector) == 2*sector);
    CHECK(storage_slot_pitch(sector + 1, 1, sector) == 3*sector);

    geometry geo;
    geo.n_layers = 3;
    geo.n_experts = 4;
    geo.layer_class = {0, 1, 1};
    geo.class_layers = {1, 2};
    geo.class_bytes = {{1, 1, 1}, {sector, 1, 1}};
    const std::vector<std::array<size_t, 3>> tails = {{0, 0, 0}, {1, 0, 0}};

    const auto separate = plan_storage_classes(geo, tails, sector, 3, /*merge=*/false);
    CHECK(separate.valid());
    CHECK(separate.storages() == 2);
    CHECK(separate.stride(0) == 3*sector);
    CHECK(separate.stride(1) == 4*sector);
    CHECK(plan_storage_classes(geo, tails, sector, 1).storages() == 2);

    // A larger prompt floor makes one shared ring worthwhile despite the padding.
    auto merged = plan_storage_classes(geo, tails, sector, 3);
    CHECK(merged.valid());
    CHECK((merged.members == std::vector<std::vector<int>>{{0, 1}}));
    CHECK(merged.storage_of[0] == 0 && merged.storage_of[1] == 0);
    CHECK(merged.class_pitch(0) == 4*sector);
    CHECK(merged.place({2, 3}, {4}));
    CHECK(merged.resident_slot(0, 1) == 1 && merged.resident_slot(1, 2) == 4);
    CHECK(merged.ring_base[0] == 5 && merged.slots(0) == 9);
    CHECK(merged.ring_total() == 4 && merged.ring_bytes() == 16*sector);
    CHECK(merged.tail_bytes() == 1 && merged.arena_bytes() == 36*sector + 1);

    const expert_slot_table vram = {{0, -1, -1, -1}, {0, 1, -1, -1}, {-1, -1, -1, -1}};
    const expert_slot_table host = {{1}, {2, 3}, {1, 2, 3}};
    CHECK(storage_demand_bound(4, 2, 0) == 0);
    CHECK(storage_demand_bound(4, 2, 1) == 2);
    CHECK(storage_demand_bound(4, 2, 3) == 4);
    const auto floors = storage_floors(geo, separate, &vram, &host, 4);
    CHECK((floors == std::vector<int>{2, 1}));
    CHECK((storage_floors(geo, merged, &vram, &host, 4) == std::vector<int>{2}));
    CHECK((storage_floors(geo, merged, &vram, &host, 1) == std::vector<int>{1}));

    const size_t extra = separate.stride(0) + separate.stride(1);
    const size_t floor_bytes = 2*separate.stride(0) + separate.stride(1);
    CHECK((factor_rings(floors, 1.5, {3, 5}) == std::vector<int>{3, 2}));
    CHECK(shrink_rings(separate, floors, {4, 3}, 0) == floors);
    CHECK((shrink_rings(separate, floors, {4, 3}, extra) == std::vector<int>{3, 2}));
    CHECK(split_ring(separate, floors, {1, 1}, {4, 3}, floor_bytes - 1) == floors);
    CHECK((split_ring(separate, floors, {1, 1}, {4, 3}, floor_bytes + extra) == std::vector<int>{3, 2}));
}
