#include "dsv41_mode_b1_ext.hpp"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <vector>

using namespace dsv41;

int main() {
  {
    std::vector<int32_t> drafts{10, 20, 30};
    std::vector<float> dconf{0.9f, 0.8f, 0.7f};
    CrystalDraftResult cr{};
    cr.n_mask = 6;
    cr.tokens = {10, 20, 30, 40, 50, 60};
    cr.radii  = {0.9f, 0.85f, 0.8f, 0.75f, 0.65f, 0.20f};
    const int added = ModeB1B2Graft::extend_linear(drafts, dconf, cr, 10, 2, 0.5f);
    assert(added == 2);
    assert(drafts.size() == 5 && drafts[3] == 40 && drafts[4] == 50);
  }
  {
    int32_t t_tokens[16]  = {99, 10, 20, 30, 40, 50};
    int32_t t_parents[16] = {-1,  0,  1,  2,  3,  4};
    int32_t t_depths[16]  = { 0,  1,  2,  3,  4,  5};
    int T = 6;
    CrystalDraftResult cr{};
    cr.n_mask = 8;
    cr.tokens = {10, 20, 30, 40, 50, 60, 70, 80};
    cr.radii  = {0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.8f, 0.7f, 0.6f};
    const int added = ModeB1B2Graft::graft_into_tree(t_tokens, t_parents, t_depths, T, cr, 16, 10, 0.5f);
    assert(added == 3 && T == 9);
    assert(t_tokens[6] == 60 && t_parents[6] == 5 && t_depths[6] == 6);
    assert(t_tokens[8] == 80 && t_parents[8] == 7 && t_depths[8] == 8);
  }
  {
    int32_t t_tokens[16]  = {99, 10, 20, 30, 40, 50, 11, 12, 13, 14, 15, 16, 17, 18};
    int32_t t_parents[16] = {-1,  0,  1,  2,  3,  4,  0,  6,  7,  0,  9, 10,  0, 12};
    int32_t t_depths[16]  = { 0,  1,  2,  3,  4,  5,  1,  2,  3,  1,  2,  3,  1,  2};
    int T = 14;
    CrystalDraftResult cr{};
    cr.n_mask = 6;
    cr.tokens = {777, 778, 779, 780, 781, 782};
    cr.radii  = {0.8f, 0.8f, 0.8f, 0.8f, 0.8f, 0.8f};
    const int added = ModeB1B2Graft::graft_into_tree(t_tokens, t_parents, t_depths, T, cr, 16, 10, 0.3f);
    assert(added == 2 && T == 16);
    assert(t_tokens[14] == 777 && t_parents[14] == 0 && t_depths[14] == 1);
    assert(t_tokens[15] == 778 && t_parents[15] == 14 && t_depths[15] == 2);
  }
  std::printf("ALL_DSV41_CRYSTAL_WIRING_TESTS_PASSED\n");
  return 0;
}
