/*

Copyright 2016 Emanuele Vespa, Imperial College London 

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
this list of conditions and the following disclaimer in the documentation
and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its contributors
may be used to endorse or promote products derived from this software without
specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE. 

*/

#include "octree.hpp"
#include "math_utils.h"
#include "interpolation/interp_gather.hpp"
#include "gtest/gtest.h"

typedef float testT;

template <>
struct voxel_traits<testT> {
  typedef float ComputeType;
  typedef float StoredType;
  static inline ComputeType empty(){ return 0.f; }
  static inline ComputeType initValue(){ return 1.f; }
  static inline StoredType translate(const ComputeType value) {
     return value;
  }
};

class GatherTest : public ::testing::Test {
  protected:
    virtual void SetUp() {
      oct_.init(512, 5);
      const int3 blocks[10] = {{56, 12, 254}, {87, 32, 423}, {128, 128, 128},
      {136, 128, 128}, {128, 136, 128}, {136, 136, 128}, 
      {128, 128, 136}, {136, 128, 136}, {128, 136, 136}, {136, 136, 136}};
      octlib::key_t alloc_list[10];
      for(int i = 0; i < 10; ++i) {
        alloc_list[i] = oct_.hash(blocks[i].x, blocks[i].y, blocks[i].z);
      }
      oct_.allocate(alloc_list, 10);
    }

  typedef Octree<testT> OctreeF;
  OctreeF oct_;
};

TEST_F(GatherTest, Init) {
  EXPECT_EQ(oct_.get(137, 138, 130), voxel_traits<testT>::initValue());
}

TEST_F(GatherTest, GatherLocal) {
  float points[8];
  const int3 base = {136, 128, 136};
  gather_points(oct_, base, [](const auto& val){ return val; }, points);

  for(int i = 0; i < 8; ++i) {
    EXPECT_EQ(points[i], voxel_traits<testT>::initValue());
  }
}

TEST_F(GatherTest, ZCrosses) {
  float points[8];
  const uint blockSize = VoxelBlock<testT>::side;
  const int3 base = {132, 128, 135};
  unsigned int crossmask = ((base.x % blockSize) == blockSize - 1 << 2) | 
                           ((base.y % blockSize) == blockSize - 1 << 1) |
                            (base.z % blockSize) == blockSize - 1;
  ASSERT_EQ(crossmask, 1);
  VoxelBlock<testT> * block = oct_.fetch(base.x, base.y, base.z);
  gather_points(oct_, base, [](const auto& val){ return val; }, points);

  for(int i = 0; i < 8; ++i) {
    EXPECT_EQ(points[i], voxel_traits<testT>::initValue());
  }
}

TEST_F(GatherTest, YCrosses) {
  float points[8];
  const uint blockSize = VoxelBlock<testT>::side;
  const int3 base = {132, 135, 132};
  unsigned int crossmask = ((base.x % blockSize == blockSize - 1) << 2) | 
                           ((base.y % blockSize == blockSize - 1) << 1) |
                            ((base.z % blockSize) == blockSize - 1);
  ASSERT_EQ(crossmask, 2);
  VoxelBlock<testT> * block = oct_.fetch(base.x, base.y, base.z);
  gather_points(oct_, base, [](const auto& val){ return val; }, points);

  for(int i = 0; i < 8; ++i) {
    EXPECT_EQ(points[i], voxel_traits<testT>::initValue());
  }
}

TEST_F(GatherTest, XCrosses) {
  float points[8];
  const uint blockSize = VoxelBlock<testT>::side;
  const int3 base = {135, 132, 132};
  unsigned int crossmask = ((base.x % blockSize == blockSize - 1) << 2) | 
                           ((base.y % blockSize == blockSize - 1) << 1) |
                            ((base.z % blockSize) == blockSize - 1);
  ASSERT_EQ(crossmask, 4);
  VoxelBlock<testT> * block = oct_.fetch(base.x, base.y, base.z);
  gather_points(oct_, base, [](const auto& val){ return val; }, points);

  for(int i = 0; i < 8; ++i) {
    EXPECT_EQ(points[i], voxel_traits<testT>::initValue());
  }
}

TEST_F(GatherTest, YZCross) {
  float points[8];
  const uint blockSize = VoxelBlock<testT>::side;
  const int3 base = {129, 135, 135};
  unsigned int crossmask = ((base.x % blockSize == blockSize - 1) << 2) | 
                           ((base.y % blockSize == blockSize - 1) << 1) |
                            ((base.z % blockSize) == blockSize - 1);
  ASSERT_EQ(crossmask, 3);
  VoxelBlock<testT> * block = oct_.fetch(base.x, base.y, base.z);
  gather_points(oct_, base, [](const auto& val){ return val; }, points);

  for(int i = 0; i < 8; ++i) {
    EXPECT_EQ(points[i], voxel_traits<testT>::initValue());
  }
}

TEST_F(GatherTest, XZCross) {
  float points[8];
  const uint blockSize = VoxelBlock<testT>::side;
  const int3 base = {135, 131, 135};
  unsigned int crossmask = ((base.x % blockSize == blockSize - 1) << 2) | 
                           ((base.y % blockSize == blockSize - 1) << 1) |
                            ((base.z % blockSize) == blockSize - 1);
  ASSERT_EQ(crossmask, 5);
  VoxelBlock<testT> * block = oct_.fetch(base.x, base.y, base.z);
  gather_points(oct_, base, [](const auto& val){ return val; }, points);

  for(int i = 0; i < 8; ++i) {
    EXPECT_EQ(points[i], voxel_traits<testT>::initValue());
  }
}

TEST_F(GatherTest, XYCross) {
  float points[8];
  const uint blockSize = VoxelBlock<testT>::side;
  const int3 base = {135, 135, 138};
  unsigned int crossmask = ((base.x % blockSize == blockSize - 1) << 2) | 
                           ((base.y % blockSize == blockSize - 1) << 1) |
                            ((base.z % blockSize) == blockSize - 1);
  ASSERT_EQ(crossmask, 6);
  VoxelBlock<testT> * block = oct_.fetch(base.x, base.y, base.z);
  gather_points(oct_, base, [](const auto& val){ return val; }, points);

  for(int i = 0; i < 8; ++i) {
    EXPECT_EQ(points[i], voxel_traits<testT>::initValue());
  }
}

TEST_F(GatherTest, AllCross) {
  float points[8];
  const uint blockSize = VoxelBlock<testT>::side;
  const int3 base = {135, 135, 135};
  unsigned int crossmask = ((base.x % blockSize == blockSize - 1) << 2) | 
                           ((base.y % blockSize == blockSize - 1) << 1) |
                            ((base.z % blockSize) == blockSize - 1);
  ASSERT_EQ(crossmask, 7);
  VoxelBlock<testT> * block = oct_.fetch(base.x, base.y, base.z);
  gather_points(oct_, base, [](const auto& val){ return val; }, points);

  for(int i = 0; i < 8; ++i) {
    EXPECT_EQ(points[i], voxel_traits<testT>::initValue());
  }
}

namespace {
float3 naive_grad_ref(const Octree<testT>& oct, const float3 pos) {
  const int3 base = make_int3(floorf(pos));
  const float3 factor = fracf(pos);
  const int3 ll = max(base - make_int3(1), make_int3(0));
  const int3 lu = max(base, make_int3(0));
  const int3 ul = min(base + make_int3(1), make_int3(oct.size()) - make_int3(1));
  const int3 uu = min(base + make_int3(2), make_int3(oct.size()) - make_int3(1));
  auto g = [&](int x, int y, int z) -> float {
    const VoxelBlock<testT>* b = oct.fetch(x, y, z);
    return b ? b->data(make_int3(x, y, z)) : oct.init_val();
  };
  float3 grad;
  grad.x = (((g(ul.x, lu.y, lu.z) - g(ll.x, lu.y, lu.z)) * (1 - factor.x)
          + (g(uu.x, lu.y, lu.z) - g(lu.x, lu.y, lu.z)) * factor.x) * (1 - factor.y)
          + ((g(ul.x, ul.y, lu.z) - g(ll.x, ul.y, lu.z)) * (1 - factor.x)
          + (g(uu.x, ul.y, lu.z) - g(lu.x, ul.y, lu.z)) * factor.x) * factor.y) * (1 - factor.z)
         + (((g(ul.x, lu.y, ul.z) - g(ll.x, lu.y, ul.z)) * (1 - factor.x)
          + (g(uu.x, lu.y, ul.z) - g(lu.x, lu.y, ul.z)) * factor.x) * (1 - factor.y)
          + ((g(ul.x, ul.y, ul.z) - g(ll.x, ul.y, ul.z)) * (1 - factor.x)
          + (g(uu.x, ul.y, ul.z) - g(lu.x, ul.y, ul.z)) * factor.x) * factor.y) * factor.z;
  grad.y = (((g(lu.x, ul.y, lu.z) - g(lu.x, ll.y, lu.z)) * (1 - factor.x)
          + (g(ul.x, ul.y, lu.z) - g(ul.x, ll.y, lu.z)) * factor.x) * (1 - factor.y)
          + ((g(lu.x, uu.y, lu.z) - g(lu.x, lu.y, lu.z)) * (1 - factor.x)
          + (g(ul.x, uu.y, lu.z) - g(ul.x, lu.y, lu.z)) * factor.x) * factor.y) * (1 - factor.z)
         + (((g(lu.x, ul.y, ul.z) - g(lu.x, ll.y, ul.z)) * (1 - factor.x)
          + (g(ul.x, ul.y, ul.z) - g(ul.x, ll.y, ul.z)) * factor.x) * (1 - factor.y)
          + ((g(lu.x, uu.y, ul.z) - g(lu.x, lu.y, ul.z)) * (1 - factor.x)
          + (g(ul.x, uu.y, ul.z) - g(ul.x, lu.y, ul.z)) * factor.x) * factor.y) * factor.z;
  grad.z = (((g(lu.x, lu.y, ul.z) - g(lu.x, lu.y, ll.z)) * (1 - factor.x)
          + (g(ul.x, lu.y, ul.z) - g(ul.x, lu.y, ll.z)) * factor.x) * (1 - factor.y)
          + ((g(lu.x, ul.y, ul.z) - g(lu.x, ul.y, ll.z)) * (1 - factor.x)
          + (g(ul.x, ul.y, ul.z) - g(ul.x, ul.y, ll.z)) * factor.x) * factor.y) * (1 - factor.z)
         + (((g(lu.x, lu.y, uu.z) - g(lu.x, lu.y, lu.z)) * (1 - factor.x)
          + (g(ul.x, lu.y, uu.z) - g(ul.x, lu.y, lu.z)) * factor.x) * (1 - factor.y)
          + ((g(lu.x, ul.y, uu.z) - g(lu.x, ul.y, lu.z)) * (1 - factor.x)
          + (g(ul.x, ul.y, uu.z) - g(ul.x, ul.y, lu.z)) * factor.x) * factor.y) * factor.z;
  return grad * make_float3(oct.dim() / oct.size(), oct.dim() / oct.size(),
                            oct.dim() / oct.size()) * (0.5f);
}
} // namespace

TEST_F(GatherTest, CachedGatherAndInterpParity) {
  auto& blocks = oct_.getBlockBuffer();
  for (size_t i = 0; i < blocks.size(); ++i) {
    VoxelBlock<testT>* blk = blocks[static_cast<int>(i)];
    const int3 bc = blk->coordinates();
    for (int z = 0; z < 8; ++z)
      for (int y = 0; y < 8; ++y)
        for (int x = 0; x < 8; ++x) {
          const int3 v = make_int3(bc.x + x, bc.y + y, bc.z + z);
          blk->data(v, 0.01f * v.x + 0.02f * v.y - 0.03f * v.z);
        }
  }

  auto select = [](const float& v) { return v; };
  const int3 bases[9] = {
    {130, 130, 130}, // crossmask 0 (local)
    {132, 128, 135}, // crossmask 1 (z)
    {132, 135, 132}, // crossmask 2 (y)
    {129, 135, 135}, // crossmask 3 (y,z)
    {135, 132, 132}, // crossmask 4 (x)
    {135, 131, 135}, // crossmask 5 (x,z)
    {135, 135, 138}, // crossmask 6 (x,y)
    {135, 135, 135}, // crossmask 7 (x,y,z)
    {56, 12, 254},   // isolated block with unallocated neighbors
  };
  const VoxelBlock<testT>* stale_blocks[4] = {
    oct_.fetch(87, 32, 423),   // differs on x, y, z
    oct_.fetch(136, 128, 128), // differs only on x vs (128,128,128)
    oct_.fetch(128, 136, 128), // differs only on y vs (128,128,128)
    oct_.fetch(128, 128, 136), // differs only on z vs (128,128,128)
  };
  for (int s = 0; s < 4; ++s) {
    ASSERT_NE(stale_blocks[s], nullptr);
  }

  for (int i = 0; i < 9; ++i) {
    const int3 b = bases[i];
    const VoxelBlock<testT>* exact_block = oct_.fetch(b.x, b.y, b.z);
    float pts_uncached[8], pts_exact[8], pts_stale[8];
    gather_points(oct_, b, select, pts_uncached);
    gather_points(oct_, b, select, pts_exact, exact_block);
    for (int k = 0; k < 8; ++k) {
      EXPECT_FLOAT_EQ(pts_exact[k], pts_uncached[k]);
    }
    const float3 pos = make_float3(b.x + 0.35f, b.y + 0.65f, b.z + 0.25f);
    const float v_uncached = oct_.interp(pos, select);
    const float v_exact = oct_.interp(pos, select, exact_block);
    EXPECT_FLOAT_EQ(v_exact, v_uncached);
    for (int s = 0; s < 4; ++s) {
      gather_points(oct_, b, select, pts_stale, stale_blocks[s]);
      for (int k = 0; k < 8; ++k) {
        EXPECT_FLOAT_EQ(pts_stale[k], pts_uncached[k]);
      }
      EXPECT_FLOAT_EQ(oct_.interp(pos, select, stale_blocks[s]), v_uncached);
    }
  }
}

TEST_F(GatherTest, GradAllPathsMatchReference) {
  auto& blocks = oct_.getBlockBuffer();
  for (size_t i = 0; i < blocks.size(); ++i) {
    VoxelBlock<testT>* blk = blocks[static_cast<int>(i)];
    const int3 bc = blk->coordinates();
    for (int z = 0; z < 8; ++z)
      for (int y = 0; y < 8; ++y)
        for (int x = 0; x < 8; ++x) {
          const int3 v = make_int3(bc.x + x, bc.y + y, bc.z + z);
          const float val = 0.01f * v.x + 0.0003f * v.x * v.y
                          - 0.02f * v.y + 0.0005f * v.y * v.z + 0.03f * v.z;
          blk->data(v, val);
        }
  }

  auto select = [](const float& v) { return v; };
  for (int lz = 0; lz < 8; ++lz) {
    for (int ly = 0; ly < 8; ++ly) {
      for (int lx = 0; lx < 8; ++lx) {
        const float3 pos = make_float3(128.25f + lx, 128.5f + ly, 128.75f + lz);
        const float3 got = oct_.grad(pos, select);
        const float3 ref = naive_grad_ref(oct_, pos);
        EXPECT_FLOAT_EQ(got.x, ref.x);
        EXPECT_FLOAT_EQ(got.y, ref.y);
        EXPECT_FLOAT_EQ(got.z, ref.z);
      }
    }
  }

  const float3 edge_cases[6] = {
    {138.3f, 138.4f, 138.5f},   // fully interior in allocated block (136,136,136)
    {56.2f, 12.6f, 254.4f},     // isolated block, unallocated neighbors on all sides
    {10.4f, 20.5f, 30.6f},      // unallocated region (n == NULL)
    {0.25f, 0.5f, 0.75f},       // lower volume boundary clamp
    {511.25f, 511.5f, 511.75f}, // upper volume boundary clamp
    {-0.5f, 0.25f, 0.25f},      // negative coordinate (base.x == -1)
  };
  for (int i = 0; i < 6; ++i) {
    const float3 got = oct_.grad(edge_cases[i], select);
    const float3 ref = naive_grad_ref(oct_, edge_cases[i]);
    EXPECT_FLOAT_EQ(got.x, ref.x);
    EXPECT_FLOAT_EQ(got.y, ref.y);
    EXPECT_FLOAT_EQ(got.z, ref.z);
  }
}
