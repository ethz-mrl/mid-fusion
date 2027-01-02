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

#ifndef OCTREE_H
#define OCTREE_H

#include <cstring>
#include <math_utils.h>
#include <octree_defines.h>
#include <utils/morton_utils.hpp>
#include "octant_ops.hpp"
#include <algorithm>
#include <tuple>
#include <parallel/algorithm>
#include <node.hpp>
#include <utils/memory_pool.hpp>
#include <algorithms/unique.hpp>
#include <geometry/aabb_collision.hpp>
#include <interpolation/interp_gather.hpp>


inline int __float_as_int(float value){

  union float_as_int {
    float f;
    int i;
  };

  float_as_int u;
  u.f = value;
  return u.i;
}

inline float __int_as_float(int value){

  union int_as_float {
    int i;
    float f;
  };

  int_as_float u;
  u.i = value;
  return u.f;
}

template <typename T>
class ray_iterator;
template <typename T>
class leaf_iterator;

template <typename T>
class Octree
{

public:

  typedef voxel_traits<T> traits_type;
  typedef typename traits_type::ComputeType compute_type;
  typedef typename traits_type::StoredType stored_type;
  compute_type empty() const { return traits_type::empty(); }
  compute_type init_val() const { return traits_type::initValue(); }

  // Compile-time constant expressions
  // # of voxels per side in a voxel block
  static constexpr unsigned int blockSide = BLOCK_SIDE;
  // maximum tree depth in bits
  static constexpr unsigned int max_depth = ((sizeof(octlib::key_t)*8)/3);
  // Tree depth at which blocks are found
  static constexpr unsigned int block_depth = max_depth - log2_const(BLOCK_SIDE);


  Octree(){
  };

  ~Octree(){
  }

  /*! \brief Initialises the octree attributes
   * \param size number of voxels per side of the cube
   * \param dim cube extension per side, in meter
   */
  void init(int size, float dim);

  inline int size() const { return size_; }
  inline float dim() const { return dim_; }
  inline Node<T>* root() const { return root_; }

  /*! \brief Retrieves voxel value at coordinates (x,y,z), if not present it 
   * allocates it. This method is not thread safe.
   * \param x x coordinate in interval [0, size]
   * \param y y coordinate in interval [0, size]
   * \param z z coordinate in interval [0, size]
   */
  void set(const int x, const int y, const int z, const compute_type val);

  /*! \brief Retrieves voxel value at coordinates (x,y,z)
   * \param x x coordinate in interval [0, size]
   * \param y y coordinate in interval [0, size]
   * \param z z coordinate in interval [0, size]
   */
  compute_type get(const int x, const int y, const int z) const;
  compute_type get_fine(const int x, const int y, const int z) const;

  /*! \brief Fetch the voxel block at which contains voxel  (x,y,z)
   * \param x x coordinate in interval [0, size]
   * \param y y coordinate in interval [0, size]
   * \param z z coordinate in interval [0, size]
   */
  VoxelBlock<T> * fetch(const int x, const int y, const int z) const;

  /*! \brief Fetch the voxel block at which contains voxel  (x,y,z)
   * \param x x coordinate in interval [0, size]
   * \param y y coordinate in interval [0, size]
   * \param z z coordinate in interval [0, size]
   * \param depth maximum depth to be searched 
   */
  Node<T> * fetch_octant(const int x, const int y, const int z, 
      const int depth) const;

  /*! \brief Interp voxel value at voxel position  (x,y,z)
   * \param pos three-dimensional coordinates in which each component belongs 
   * to the interval [0, size]
   * \return signed distance function value at voxel position (x, y, z)
   */

  template <typename FieldSelect>
  float interp(const float3 pos, FieldSelect f) const;

  template <typename FieldSelect>
  float interp(const float3 pos, FieldSelect f,
      const VoxelBlock<T>* cached) const;

  /*! \brief Compute the gradient at voxel position  (x,y,z)
   * \param pos three-dimensional coordinates in which each component belongs 
   * to the interval [0, size]
   * \return gradient at voxel position pos
   */
  float3 grad(const float3 pos) const;

  template <typename FieldSelect>
  float3 grad(const float3 pos, FieldSelect selector) const;

  /*! \brief Cast a ray to find the closest signed distance function 
   * intersection.
   * \param pos camera pixel from which the ray is originating 
   * \param view camera SE3 pose 
   * \param nearPlane search range (in meters) 
   * \param farPlane maximum search range (in meters) 
   * \param mu signed distance function truncation value (in meters) 
   * \param step ray-casting step size (usually proportional to 
   * the voxel spacing 
   * \param largeStep larger step size (usually a fraction of mu)
   * \return float4 with the first three coordinates indicating the 
   * intersection position and the last one the distance travelled 
   * (in metric units). If no intersection is found the last coordinate is set
   * to 0.
   */

  float4 raycast(const uint2 pos, const Matrix4 view,
      const float nearPlane, const float farPlane, const float mu,
      const float step, const float largeStep) const;

  /*! \brief Get the list of allocated block. If the active switch is set to
   * true then only the visible blocks are retrieved.
   * \param blocklist output vector of allocated blocks
   * \param active boolean switch. Set to true to retrieve visible, allocated 
   * blocks, false to retrieve all allocated blocks.
   */
  void getBlockList(std::vector<VoxelBlock<T> *>& blocklist, bool active);
  MemoryPool<VoxelBlock<T> >& getBlockBuffer(){ return block_memory_; };
  MemoryPool<Node<T> >& getNodesBuffer(){ return nodes_buffer_; };
  /*! \brief Computes the morton code of the block containing voxel 
   * at coordinates (x,y,z)
   * \param x x coordinate in interval [0, size]
   * \param y y coordinate in interval [0, size]
   * \param z z coordinate in interval [0, size]
   */
  octlib::key_t hash(const int x, const int y, const int z) {
    const int scale = max_level_ - log2_const(blockSide); // depth of blocks
    return octlib::keyops::encode(x, y, z, scale, max_level_);   
  }

  octlib::key_t hash(const int x, const int y, const int z, octlib::key_t scale) {
    return octlib::keyops::encode(x, y, z, scale, max_level_); 
  }

  /*! \brief allocate a set of voxel blocks via their positional key  
   * \param keys collection of voxel block keys to be allocated (i.e. their 
   * morton number)
   * \param number of keys in the keys array
   */
  bool allocate(octlib::key_t *keys, int num_elem);
  bool alloc_update(octlib::key_t *keys, int num_elem);

  /*! \brief Counts the number of blocks allocated
   * \return number of voxel blocks allocated
   */
  int leavesCount();

  /*! \brief Counts the number of internal nodes
   * \return number of internal nodes
   */
  int nodeCount();

  void printMemStats(){
    // memory.printStats();
  };

private:

  struct stack_entry {
    int scale;
    Node<T> * parent;
    float t_max;
  };

  Node<T> * root_;
  int size_;
  float dim_;
  int max_level_;
  MemoryPool<VoxelBlock<T> > block_memory_;
  MemoryPool<Node<T> > nodes_buffer_;

  friend class ray_iterator<T>;
  friend class leaf_iterator<T>;

  // Allocation specific variables
  octlib::key_t* keys_at_level_;
  int reserved_;

  // Private implementation of cached methods
  compute_type get(const int x, const int y, const int z, VoxelBlock<T>* cached) const;
  compute_type get(const float3 pos, VoxelBlock<T>* cached) const;

  // Parallel allocation of a given tree level for a set of input keys.
  // Pre: levels above target_level must have been already allocated
  bool allocateLevel(octlib::key_t * keys, int num_tasks, int target_level);
  bool updateLevel(octlib::key_t * keys, int num_tasks, int target_level, 
      const octlib::key_t scale_mask = 0x0);

  void reserveBuffers(const int n);

  // General helpers

  int leavesCountRecursive(Node<T> *);
  int nodeCountRecursive(Node<T> *);
  void getActiveBlockList(Node<T> *, std::vector<VoxelBlock<T> *>& blocklist);
  void getAllocatedBlockList(Node<T> *, std::vector<VoxelBlock<T> *>& blocklist);

  void deleteNode(Node<T> ** node);
  void deallocateTree(){ deleteNode(&root_); }
};


template <typename T>
inline typename Octree<T>::compute_type Octree<T>::get(const float3 p, 
    VoxelBlock<T>* cached) const {

  const int3 pos = make_int3((p.x * size_ / dim_),
      (p.y * size_ / dim_),
      (p.z * size_ / dim_));

  if(cached != NULL){
    int3 lower = cached->coordinates();
    int3 upper = lower + (blockSide-1);
    if(in(pos.x, lower.x, upper.x) && in(pos.y, lower.y, upper.y) &&
       in(pos.z, lower.z, upper.z)){
      return cached->data(pos);
    }
  }

  Node<T> * n = root_;
  if(!n) {
    return empty();
  }

  // Get the block.

  uint edge = size_ >> 1;
  for(; edge >= blockSide; edge = edge >> 1){
    n = n->child((pos.x & edge) > 0, (pos.y & edge) > 0, (pos.z & edge) > 0);
    if(!n){
    return empty();
    }
  }

  // Get the element in the voxel block
  return static_cast<VoxelBlock<T>*>(n)->data(pos);
}

template <typename T>
inline void  Octree<T>::set(const int x,
    const int y, const int z, const compute_type val) {

  Node<T> * n = root_;
  if(!n) {
    return;
  }

  uint edge = size_ >> 1;
  for(; edge >= blockSide; edge = edge >> 1){
    Node<T>* tmp = n->child((x & edge) > 0, (y & edge) > 0, (z & edge) > 0);
    if(!tmp){
      return;
    }
    n = tmp;
  }

  static_cast<VoxelBlock<T> *>(n)->data(make_int3(x, y, z), val);
}


template <typename T>
inline typename Octree<T>::compute_type Octree<T>::get(const int x,
    const int y, const int z) const {

  Node<T> * n = root_;
  if(!n) {
    return init_val();
  }

  uint edge = size_ >> 1;
  for(; edge >= blockSide; edge = edge >> 1){
    const int childid = ((x & edge) > 0) +  2 * ((y & edge) > 0) +  4*((z & edge) > 0);
    Node<T>* tmp = n->child(childid);
    if(!tmp){
      return n->value_[childid];
    }
    n = tmp;
  }

  return static_cast<VoxelBlock<T> *>(n)->data(make_int3(x, y, z));
}

template <typename T>
inline typename Octree<T>::compute_type Octree<T>::get_fine(const int x,
    const int y, const int z) const {

  Node<T> * n = root_;
  if(!n) {
    return init_val();
  }

  uint edge = size_ >> 1;
  for(; edge >= blockSide; edge = edge >> 1){
    const int childid = ((x & edge) > 0) +  2 * ((y & edge) > 0) +  4*((z & edge) > 0);
    Node<T>* tmp = n->child(childid);
    if(!tmp){
      return init_val();
    }
    n = tmp;
  }

  return static_cast<VoxelBlock<T> *>(n)->data(make_int3(x, y, z));
}

template <typename T>
inline typename Octree<T>::compute_type Octree<T>::get(const int x,
   const int y, const int z, VoxelBlock<T>* cached) const {

  if(cached != NULL){
    const int3 lower = cached->coordinates();
    const int3 upper = lower + (blockSide-1);
    if(in(x, lower.x, upper.x) && in(y, lower.y, upper.y) &&
       in(z, lower.z, upper.z)){
      return cached->data(make_int3(x, y, z));
    }
  }

  Node<T> * n = root_;
  if(!n) {
    return init_val();
  }

  uint edge = size_ >> 1;
  for(; edge >= blockSide; edge = edge >> 1){
    n = n->child((x & edge) > 0, (y & edge) > 0, (z & edge) > 0);
    if(!n){
      return init_val();
    }
  }

  return static_cast<VoxelBlock<T> *>(n)->data(make_int3(x, y, z));
}

template <typename T>
void Octree<T>::deleteNode(Node<T> **node){

  if(*node){
    for (int i = 0; i < 8; i++) {
      if((*node)->child(i)){
        deleteNode(&(*node)->child(i));
      }
    }
    if(!(*node)->isLeaf()){
      delete *node;
      *node = NULL;
    }
  }
}


template <typename T>
void Octree<T>::init(int size, float dim) {
  size_ = size;
  dim_ = dim;
  max_level_ = log2(size);
  root_ = new Node<T>();
  root_->side = size;
  reserved_ = 1024;
  keys_at_level_ = new octlib::key_t[reserved_];
  std::memset(keys_at_level_, 0, reserved_);
}

template <typename T>
inline VoxelBlock<T> * Octree<T>::fetch(const int x, const int y, 
   const int z) const {

  Node<T> * n = root_;
  if(!n) {
    return NULL;
  }

  // Get the block.
  uint edge = size_ / 2;
  for(; edge >= blockSide; edge /= 2){
    n = n->child((x & edge) > 0u, (y & edge) > 0u, (z & edge) > 0u);
    if(!n){
      return NULL;
    }
  }
  return static_cast<VoxelBlock<T>* > (n);
}

template <typename T>
inline Node<T> * Octree<T>::fetch_octant(const int x, const int y, 
   const int z, const int depth) const {

  Node<T> * n = root_;
  if(!n) {
    return NULL;
  }

  // Get the block.
  uint edge = size_ / 2;
  for(int d = 1; edge >= blockSide && d <= depth; edge /= 2, ++d){
    n = n->child((x & edge) > 0u, (y & edge) > 0u, (z & edge) > 0u);
    if(!n){
      return NULL;
    }
  }
  return n;
}

template <typename T>
template <typename FieldSelector>
float Octree<T>::interp(float3 pos, FieldSelector select) const {
  return interp(pos, select, NULL);
}

template <typename T>
template <typename FieldSelector>
float Octree<T>::interp(float3 pos, FieldSelector select,
    const VoxelBlock<T>* cached) const {
  
  const int3 base = make_int3(floorf(pos));
  const float3 factor = fracf(pos);
  const int3 lower = max(base, make_int3(0));

  float points[8];
  gather_points(*this, lower, select, points, cached);

  const float omx = 1.f - factor.x;
  const float omy = 1.f - factor.y;
  const float omz = 1.f - factor.z;

  return (((points[0] * omx
          + points[1] * factor.x) * omy
          + (points[2] * omx
          + points[3] * factor.x) * factor.y)
          * omz
          + ((points[4] * omx
          + points[5] * factor.x)
          * omy
          + (points[6] * omx
          + points[7] * factor.x)
          * factor.y) * factor.z);
}


template <typename T>
float3 Octree<T>::grad(const float3 pos) const {
  return grad(pos, [](const compute_type& val) { return val.x; });
}

template <typename T>
template <typename FieldSelector>
float3 Octree<T>::grad(const float3 pos, FieldSelector select) const {

  const int3 base = make_int3(floorf(pos));
  const float3 factor = fracf(pos);
  const int3 lower_lower = max(base - make_int3(1), make_int3(0));
  const int3 lower_upper = max(base, make_int3(0));
  const int3 upper_lower = min(base + make_int3(1),
      make_int3(size_) - make_int3(1));
  const int3 upper_upper = min(base + make_int3(2),
      make_int3(size_) - make_int3(1));
  const int3& lower = lower_upper;
  const int3& upper = upper_lower;

  using val_t = decltype(select(init_val()));
  val_t u[32];

  VoxelBlock<T>* n = fetch(base.x, base.y, base.z);
  constexpr int side = static_cast<int>(VoxelBlock<T>::side);
  constexpr int sideSq = static_cast<int>(VoxelBlock<T>::sideSq);
  constexpr int block_shift = log2_const(BLOCK_SIDE);

  const bool ordered =
      lower_lower.x <= lower.x && lower.x <= upper.x && upper.x <= upper_upper.x &&
      lower_lower.y <= lower.y && lower.y <= upper.y && upper.y <= upper_upper.y &&
      lower_lower.z <= lower.z && lower.z <= upper.z && upper.z <= upper_upper.z;

  bool filled = false;
  if (ordered) {
    // Fast path 1: inner 2x2x2 cube [lower, upper]^3 lies within block `n`
    // (~67% of voxels: local coords in [0..6]). Every face cap then lies
    // entirely in either `n` itself or a single face-adjacent block.
    if (n != NULL) {
      const int3 bc = n->coordinates();
      if (lower.x >= bc.x && upper.x < bc.x + side &&
          lower.y >= bc.y && upper.y < bc.y + side &&
          lower.z >= bc.z && upper.z < bc.z + side) {
        const stored_type* raw = n->getBlockRawPtr();
        const int x0 = lower.x - bc.x;
        const int x1 = upper.x - bc.x;
        const int y0 = (lower.y - bc.y) * side;
        const int y1 = (upper.y - bc.y) * side;
        const int z0 = (lower.z - bc.z) * sideSq;
        const int z1 = (upper.z - bc.z) * sideSq;
        const val_t init_selected = select(init_val());
        auto at = [&select](const VoxelBlock<T>* blk, const stored_type* ptr, int idx) -> val_t {
          return select(blk->translate(ptr[idx]));
        };
        auto fill_quad = [&](int dst, const VoxelBlock<T>* blk,
                             int a0, int a1, int b0, int b1, int fixed) {
          if (!blk) {
            u[dst] = u[dst + 1] = u[dst + 2] = u[dst + 3] = init_selected;
            return;
          }
          const stored_type* r = blk->getBlockRawPtr();
          u[dst]     = at(blk, r, fixed + a0 + b0);
          u[dst + 1] = at(blk, r, fixed + a1 + b0);
          u[dst + 2] = at(blk, r, fixed + a0 + b1);
          u[dst + 3] = at(blk, r, fixed + a1 + b1);
        };

        u[0] = at(n, raw, x0 + y0 + z0); u[1] = at(n, raw, x1 + y0 + z0);
        u[2] = at(n, raw, x0 + y1 + z0); u[3] = at(n, raw, x1 + y1 + z0);
        u[4] = at(n, raw, x0 + y0 + z1); u[5] = at(n, raw, x1 + y0 + z1);
        u[6] = at(n, raw, x0 + y1 + z1); u[7] = at(n, raw, x1 + y1 + z1);

        const VoxelBlock<T>* bxm = (lower_lower.x >= bc.x) ? n : fetch(lower_lower.x, lower.y, lower.z);
        const VoxelBlock<T>* bxp = (upper_upper.x < bc.x + side) ? n : fetch(upper_upper.x, lower.y, lower.z);
        const VoxelBlock<T>* bym = (lower_lower.y >= bc.y) ? n : fetch(lower.x, lower_lower.y, lower.z);
        const VoxelBlock<T>* byp = (upper_upper.y < bc.y + side) ? n : fetch(lower.x, upper_upper.y, lower.z);
        const VoxelBlock<T>* bzm = (lower_lower.z >= bc.z) ? n : fetch(lower.x, lower.y, lower_lower.z);
        const VoxelBlock<T>* bzp = (upper_upper.z < bc.z + side) ? n : fetch(lower.x, lower.y, upper_upper.z);

        fill_quad(8,  bxm, y0, y1, z0, z1, bxm ? (lower_lower.x - bxm->coordinates().x) : 0);
        fill_quad(12, bxp, y0, y1, z0, z1, bxp ? (upper_upper.x - bxp->coordinates().x) : 0);
        fill_quad(16, bym, x0, x1, z0, z1, bym ? (lower_lower.y - bym->coordinates().y) * side : 0);
        fill_quad(20, byp, x0, x1, z0, z1, byp ? (upper_upper.y - byp->coordinates().y) * side : 0);
        fill_quad(24, bzm, x0, x1, y0, y1, bzm ? (lower_lower.z - bzm->coordinates().z) * sideSq : 0);
        fill_quad(28, bzp, x0, x1, y0, y1, bzp ? (upper_upper.z - bzp->coordinates().z) * sideSq : 0);
        filled = true;
      }
    }

    // Fast path 2: inner cube crosses a block boundary (local == 7 on >=1 axis)
    // or `n` is unallocated. blockSide >= 4 guarantees at most 2 blocks per axis.
    if (!filled) {
      const int bx0 = lower_lower.x >> block_shift;
      const int by0 = lower_lower.y >> block_shift;
      const int bz0 = lower_lower.z >> block_shift;
      const unsigned int dx_blk = static_cast<unsigned int>((upper_upper.x >> block_shift) - bx0);
      const unsigned int dy_blk = static_cast<unsigned int>((upper_upper.y >> block_shift) - by0);
      const unsigned int dz_blk = static_cast<unsigned int>((upper_upper.z >> block_shift) - bz0);
      if (dx_blk <= 1u && dy_blk <= 1u && dz_blk <= 1u) {
        const VoxelBlock<T>* blocks[8] = {NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL};
        unsigned char fetched_mask = 0;
        const unsigned int bslot_x = static_cast<unsigned int>((base.x >> block_shift) - bx0);
        const unsigned int bslot_y = static_cast<unsigned int>((base.y >> block_shift) - by0);
        const unsigned int bslot_z = static_cast<unsigned int>((base.z >> block_shift) - bz0);
        if (bslot_x <= 1u && bslot_y <= 1u && bslot_z <= 1u) {
          const unsigned int s = bslot_x | (bslot_y << 1) | (bslot_z << 2);
          blocks[s] = n;
          fetched_mask = static_cast<unsigned char>(1u << s);
        }
        const int3 pts[32] = {
          {lower.x, lower.y, lower.z}, {upper.x, lower.y, lower.z},
          {lower.x, upper.y, lower.z}, {upper.x, upper.y, lower.z},
          {lower.x, lower.y, upper.z}, {upper.x, lower.y, upper.z},
          {lower.x, upper.y, upper.z}, {upper.x, upper.y, upper.z},
          {lower_lower.x, lower.y, lower.z}, {lower_lower.x, upper.y, lower.z},
          {lower_lower.x, lower.y, upper.z}, {lower_lower.x, upper.y, upper.z},
          {upper_upper.x, lower.y, lower.z}, {upper_upper.x, upper.y, lower.z},
          {upper_upper.x, lower.y, upper.z}, {upper_upper.x, upper.y, upper.z},
          {lower.x, lower_lower.y, lower.z}, {upper.x, lower_lower.y, lower.z},
          {lower.x, lower_lower.y, upper.z}, {upper.x, lower_lower.y, upper.z},
          {lower.x, upper_upper.y, lower.z}, {upper.x, upper_upper.y, lower.z},
          {lower.x, upper_upper.y, upper.z}, {upper.x, upper_upper.y, upper.z},
          {lower.x, lower.y, lower_lower.z}, {upper.x, lower.y, lower_lower.z},
          {lower.x, upper.y, lower_lower.z}, {upper.x, upper.y, lower_lower.z},
          {lower.x, lower.y, upper_upper.z}, {upper.x, lower.y, upper_upper.z},
          {lower.x, upper.y, upper_upper.z}, {upper.x, upper.y, upper_upper.z}
        };
        const val_t init_selected = select(init_val());
        for (int i = 0; i < 32; ++i) {
          const int x = pts[i].x;
          const int y = pts[i].y;
          const int z = pts[i].z;
          const unsigned int s =
              static_cast<unsigned int>((x >> block_shift) - bx0) |
              (static_cast<unsigned int>((y >> block_shift) - by0) << 1) |
              (static_cast<unsigned int>((z >> block_shift) - bz0) << 2);
          const unsigned char bit = static_cast<unsigned char>(1u << s);
          if (!(fetched_mask & bit)) {
            blocks[s] = fetch(x, y, z);
            fetched_mask |= bit;
          }
          const VoxelBlock<T>* blk = blocks[s];
          if (!blk) {
            u[i] = init_selected;
          } else {
            const int3 bc = blk->coordinates();
            const int lx = x - bc.x;
            const int ly = y - bc.y;
            const int lz = z - bc.z;
            u[i] = select(blk->translate(
                blk->getBlockRawPtr()[lx + ly * side + lz * sideSq]));
          }
        }
        filled = true;
      }
    }
  }

  if (!filled) {
    // Fallback for out-of-range coordinates outside [0, size).
    const int3 pts[32] = {
      {lower.x, lower.y, lower.z}, {upper.x, lower.y, lower.z},
      {lower.x, upper.y, lower.z}, {upper.x, upper.y, lower.z},
      {lower.x, lower.y, upper.z}, {upper.x, lower.y, upper.z},
      {lower.x, upper.y, upper.z}, {upper.x, upper.y, upper.z},
      {lower_lower.x, lower.y, lower.z}, {lower_lower.x, upper.y, lower.z},
      {lower_lower.x, lower.y, upper.z}, {lower_lower.x, upper.y, upper.z},
      {upper_upper.x, lower.y, lower.z}, {upper_upper.x, upper.y, lower.z},
      {upper_upper.x, lower.y, upper.z}, {upper_upper.x, upper.y, upper.z},
      {lower.x, lower_lower.y, lower.z}, {upper.x, lower_lower.y, lower.z},
      {lower.x, lower_lower.y, upper.z}, {upper.x, lower_lower.y, upper.z},
      {lower.x, upper_upper.y, lower.z}, {upper.x, upper_upper.y, lower.z},
      {lower.x, upper_upper.y, upper.z}, {upper.x, upper_upper.y, upper.z},
      {lower.x, lower.y, lower_lower.z}, {upper.x, lower.y, lower_lower.z},
      {lower.x, upper.y, lower_lower.z}, {upper.x, upper.y, lower_lower.z},
      {lower.x, lower.y, upper_upper.z}, {upper.x, lower.y, upper_upper.z},
      {lower.x, upper.y, upper_upper.z}, {upper.x, upper.y, upper_upper.z}
    };
    for (int i = 0; i < 32; ++i) {
      u[i] = select(get(pts[i].x, pts[i].y, pts[i].z, n));
    }
  }

  const float omx = 1.f - factor.x;
  const float omy = 1.f - factor.y;
  const float omz = 1.f - factor.z;

  float3 gradient;
  gradient.x = (((u[1] - u[8]) * omx + (u[12] - u[0]) * factor.x) * omy
      + ((u[3] - u[9]) * omx + (u[13] - u[2]) * factor.x) * factor.y) * omz
    + (((u[5] - u[10]) * omx + (u[14] - u[4]) * factor.x) * omy
      + ((u[7] - u[11]) * omx + (u[15] - u[6]) * factor.x) * factor.y) * factor.z;

  gradient.y = (((u[2] - u[16]) * omx + (u[3] - u[17]) * factor.x) * omy
      + ((u[20] - u[0]) * omx + (u[21] - u[1]) * factor.x) * factor.y) * omz
    + (((u[6] - u[18]) * omx + (u[7] - u[19]) * factor.x) * omy
      + ((u[22] - u[4]) * omx + (u[23] - u[5]) * factor.x) * factor.y) * factor.z;

  gradient.z = (((u[4] - u[24]) * omx + (u[5] - u[25]) * factor.x) * omy
      + ((u[6] - u[26]) * omx + (u[7] - u[27]) * factor.x) * factor.y) * omz
    + (((u[28] - u[0]) * omx + (u[29] - u[1]) * factor.x) * omy
      + ((u[30] - u[2]) * omx + (u[31] - u[3]) * factor.x) * factor.y) * factor.z;

  return gradient
    * make_float3(dim_ / size_, dim_ / size_, dim_ / size_)
    * (0.5f);
}

template <typename T>
int Octree<T>::leavesCount(){
  return leavesCountRecursive(root_);
}

template <typename T>
int Octree<T>::leavesCountRecursive(Node<T> * n){

  if(!n) return 0;

  if(n->isLeaf()){
    return 1;
  }

  int sum = 0;

  for (int i = 0; i < 8; i++){
    sum += leavesCountRecursive(n->child(i));
  }

  return sum;
}

template <typename T>
int Octree<T>::nodeCount(){
  return nodeCountRecursive(root_);
}

template <typename T>
int Octree<T>::nodeCountRecursive(Node<T> * node){
  if (!node) {
    return 0;
  }

  int n = 1;
  for (int i = 0; i < 8; ++i) {
    n += (n ? nodeCountRecursive((node)->child(i)) : 0);
  }
  return n;
}

template <typename T>
void Octree<T>::reserveBuffers(const int n){

  if(n > reserved_){
    // std::cout << "Reserving " << n << " entries in allocation buffers" << std::endl;
    delete[] keys_at_level_;
    keys_at_level_ = new octlib::key_t[n];
    reserved_ = n;
  }
  block_memory_.reserve(n);
}

template <typename T>
bool Octree<T>::allocate(octlib::key_t *keys, int num_elem){

#ifdef _OPENMP
  __gnu_parallel::sort(keys, keys+num_elem);
#else
std::sort(keys, keys+num_elem);
#endif

  num_elem = algorithms::unique(keys, num_elem);
  reserveBuffers(num_elem);

  int last_elem = 0;
  bool success = false;

  const int leaf_level = max_level_ - log2(blockSide);
  const unsigned int shift = MAX_BITS - max_level_ - 1;
  for (int level = 1; level <= leaf_level; level++){
    const octlib::key_t mask = MASK[level + shift];
    compute_prefix(keys, keys_at_level_, num_elem, mask);
    last_elem = algorithms::unique(keys_at_level_, num_elem);
    success = allocateLevel(keys_at_level_, last_elem, level);
  }
  return success;
}

template <typename T>
bool Octree<T>::alloc_update(octlib::key_t *keys, int num_elem){

#ifdef _OPENMP
  __gnu_parallel::sort(keys, keys+num_elem);
#else
std::sort(keys, keys+num_elem);
#endif

  num_elem = algorithms::unique_multiscale(keys, num_elem, SCALE_MASK);
  reserveBuffers(num_elem);

  int last_elem = 0;
  bool success = false;

  const int leaves_level = max_level_ - log2(blockSide);
  const unsigned int shift = MAX_BITS - max_level_ - 1;
  for (int level = 1; level <= leaves_level; level++){
    const octlib::key_t mask = MASK[level + shift] | SCALE_MASK;
    compute_prefix(keys, keys_at_level_, num_elem, mask);
    last_elem = algorithms::unique_multiscale(keys_at_level_, num_elem, 
        SCALE_MASK, level);
    success = updateLevel(keys_at_level_, last_elem, level, SCALE_MASK);
  }
  return success;
}

template <typename T>
bool Octree<T>::allocateLevel(octlib::key_t* keys, int num_tasks, int target_level){

  int leaves_level = max_level_ - log2(blockSide);
  nodes_buffer_.reserve(num_tasks);

#pragma omp parallel for
  for (int i = 0; i < num_tasks; i++){
    Node<T> ** n = &root_;
    octlib::key_t myKey = keys[i];
    int edge = size_/2;

    for (int level = 1; level <= target_level; ++level){
      int index = child_id(myKey, level, max_level_); 
      Node<T> * parent = *n;
      n = &(*n)->child(index);

      if(!(*n)){
        if(level == leaves_level){
          *n = block_memory_.acquire_block();
          static_cast<VoxelBlock<T> *>(*n)->coordinates(make_int3(unpack_morton(myKey)));
          static_cast<VoxelBlock<T> *>(*n)->active(true);
          (*n)->code = myKey;
          parent->children_mask_ = parent->children_mask_ | (1 << index);
        }
        else {
          *n = nodes_buffer_.acquire_block();;
          (*n)->code = myKey;
          (*n)->side = edge;
          parent->children_mask_ = parent->children_mask_ | (1 << index);
        }
      }
      edge /= 2;
    }
  }
  return true;
}

template <typename T>
bool Octree<T>::updateLevel(octlib::key_t* keys, int num_tasks, int target_level,
    const octlib::key_t scale_mask){

  int leaves_level = max_level_ - log2(blockSide);
  nodes_buffer_.reserve(num_tasks);

#pragma omp parallel for
  for (int i = 0; i < num_tasks; i++){
    Node<T> ** n = &root_;
    octlib::key_t myKey = keys[i] & (~scale_mask);
    int edge = size_/2;

    for (int level = 1; level <= target_level; ++level){
      int index = child_id(myKey, level, max_level_); 
      Node<T> * parent = *n;
      n = &(*n)->child(index);

      if(!(*n)){
        if(level == leaves_level){
          *n = block_memory_.acquire_block();
          static_cast<VoxelBlock<T> *>(*n)->coordinates(make_int3(unpack_morton(myKey)));
          static_cast<VoxelBlock<T> *>(*n)->active(true);
          static_cast<VoxelBlock<T> *>(*n)->code = myKey | level;
          parent->children_mask_ = parent->children_mask_ | (1 << index);
        }
        else  {
          *n = nodes_buffer_.acquire_block();;
          (*n)->code = myKey | level;
          (*n)->side = edge;
          parent->children_mask_ = parent->children_mask_ | (1 << index);
        }
      }
      edge /= 2;
    }
  }
  return true;
}

template <typename T>
void Octree<T>::getBlockList(std::vector<VoxelBlock<T>*>& blocklist, bool active){
  Node<T> * n = root_;
  if(!n) return;
  if(active) getActiveBlockList(n, blocklist);
  else getAllocatedBlockList(n, blocklist);
}

template <typename T>
void Octree<T>::getActiveBlockList(Node<T> *n,
    std::vector<VoxelBlock<T>*>& blocklist){
  using tNode = Node<T>;
  if(!n) return;
  std::queue<tNode *> q;
  q.push(n);
  while(!q.empty()){
    tNode* node = q.front();
    q.pop();

    if(node->isLeaf()){
      VoxelBlock<T>* block = static_cast<VoxelBlock<T> *>(node);
      if(block->active()) blocklist.push_back(block);
      continue;
    }

    for(int i = 0; i < 8; ++i){
      if(node->child(i)) q.push(node->child(i));
    }
  }
}

template <typename T>
void Octree<T>::getAllocatedBlockList(Node<T> *,
    std::vector<VoxelBlock<T>*>& blocklist){
  for(unsigned int i = 0; i < block_memory_.size(); ++i) {
      blocklist.push_back(block_memory_[i]);
    }
  }


/*****************************************************************************
 *
 *
 * Ray iterator definition
 *
 * A modified version of the ray-caster introduced in the paper:
 * https://research.nvidia.com/publication/efficient-sparse-voxel-octrees
 *
 * Original code available at:
 * https://code.google.com/p/efficient-sparse-voxel-octrees/
 *
 * 
*****************************************************************************/

template <typename T>
class ray_iterator {

  public:
    ray_iterator(const Octree<T>& m, const float3 origin, 
        const float3 direction, float nearPlane, float farPlane) : map_(m) {

      pos_ = make_float3(1.0f, 1.0f, 1.0f);
      idx_ = 0;
      parent_ = map_.root_;
      child_ = NULL;
      scale_exp2_ = 0.5f;
      scale_ = CAST_STACK_DEPTH-1;
      min_scale_ = CAST_STACK_DEPTH - (m.max_level_ - log2_const(Octree<T>::blockSide));
      static const float epsilon = exp2f(-log2(map_.size_));
      voxelSize_ = map_.dim_/map_.size_;
      state_ = INIT; 

      direction_.x = fabsf(direction.x) < epsilon ? 
        copysignf(epsilon, direction.x) : direction.x;
      direction_.y = fabsf(direction.y) < epsilon ? 
        copysignf(epsilon, direction.y) : direction.y;
      direction_.z = fabsf(direction.z) < epsilon ? 
        copysignf(epsilon, direction.z) : direction.z;

      /* Scaling the origin to resides between coordinates [1,2] */
      const float3 scaled_origin = origin/map_.dim_ + 1.f;

      /* Precomputing the ray coefficients */
      t_coef_ = -1.f/fabs(direction_);
      t_bias_ = t_coef_ * scaled_origin;


      /* Build the octrant mask to to mirror the coordinate system such that
       * each ray component points in negative coordinates. The octree is 
       * assumed to reside at coordinates [1, 2]
       * 
       */
      octant_mask_ = 7;
      if(direction_.x > 0.0f) octant_mask_ ^=1, t_bias_.x = 3.0f * t_coef_.x - t_bias_.x;
      if(direction_.y > 0.0f) octant_mask_ ^=2, t_bias_.y = 3.0f * t_coef_.y - t_bias_.y;
      if(direction_.z > 0.0f) octant_mask_ ^=4, t_bias_.z = 3.0f * t_coef_.z - t_bias_.z;

      /* Find the min-max t ranges. */
      t_min_ = fmaxf(
          fmaxf(2.0f * t_coef_.x - t_bias_.x, 2.0f * t_coef_.y - t_bias_.y), 2.0f * t_coef_.z - t_bias_.z);
      t_max_ = fminf(fminf(t_coef_.x - t_bias_.x, t_coef_.y - t_bias_.y), t_coef_.z - t_bias_.z);
      h_ = t_max_;
      t_min_ = fmaxf(t_min_, nearPlane/map_.dim_);
      t_max_ = fminf(t_max_, farPlane/map_.dim_);

      /*
       * Initialise the ray position
       */
      if (1.5f * t_coef_.x - t_bias_.x > t_min_) idx_^= 1, pos_.x = 1.5f;
      if (1.5f * t_coef_.y - t_bias_.y > t_min_) idx_^= 2, pos_.y = 1.5f;
      if (1.5f * t_coef_.z - t_bias_.z > t_min_) idx_^= 4, pos_.z = 1.5f;

    };

    /* 
     * Advance the ray.
     */
    inline void advance_ray() {

      int step_mask = 0;
      
      step_mask = (t_corner_.x <= tc_max_) | 
          ((t_corner_.y <= tc_max_) << 1) | ((t_corner_.z <= tc_max_) << 2);
      pos_.x -= scale_exp2_ * bool(step_mask & 1);
      pos_.y -= scale_exp2_ * bool(step_mask & 2);
      pos_.z -= scale_exp2_ * bool(step_mask & 4);

      t_min_ = tc_max_;
      idx_ ^= step_mask;

      // POP if bits flips disagree with ray direction

      if ((idx_ & step_mask) != 0) {

        // Get the different bits for each component.
        // This is done by xoring the bit patterns of the new and old pos
        // (float_as_int reinterprets a floating point number as int,
        // it is a sort of reinterpret_cast). This work because the volume has
        // been scaled between [1, 2]. Still digging why this is the case. 

        unsigned int differing_bits = 0;
        if ((step_mask & 1) != 0) differing_bits |= __float_as_int(pos_.x) ^ __float_as_int(pos_.x + scale_exp2_);
        if ((step_mask & 2) != 0) differing_bits |= __float_as_int(pos_.y) ^ __float_as_int(pos_.y + scale_exp2_);
        if ((step_mask & 4) != 0) differing_bits |= __float_as_int(pos_.z) ^ __float_as_int(pos_.z + scale_exp2_);

        // Get the scale at which the two differs. Here's there are different subtlelties related to how fp are stored.
        // MIND BLOWN: differing bit (i.e. the MSB) extracted using the 
        // exponent part of the fp representation. 
        scale_ = (__float_as_int((float)differing_bits) >> 23) - 127; // position of the highest bit
        scale_exp2_ = __int_as_float((scale_ - CAST_STACK_DEPTH + 127) << 23); // exp2f(scale - s_max)
        struct stack_entry&  e = stack[scale_];
        parent_ = e.parent;
        t_max_ = e.t_max;

        // Round cube position and extract child slot index.

        int shx = __float_as_int(pos_.x) >> scale_;
        int shy = __float_as_int(pos_.y) >> scale_;
        int shz = __float_as_int(pos_.z) >> scale_;
        pos_.x = __int_as_float(shx << scale_);
        pos_.y = __int_as_float(shy << scale_);
        pos_.z = __int_as_float(shz << scale_);
        idx_  = (shx & 1) | ((shy & 1) << 1) | ((shz & 1) << 2);

        h_ = 0.0f;
        child_ = NULL;

      }
    }

    /* 
     * Descend the hiararchy and compute the next child position.
     */
    inline void descend() {
      float tv_max = fminf(t_max_, tc_max_);
      float half = scale_exp2_ * 0.5f;
      float3 t_center = half * t_coef_ + t_corner_;

      // Descend to the first child if the resulting t-span is non-empty.

      if (tc_max_ < h_) {
        stack[scale_] = {scale_, parent_, t_max_};
      }

      h_ = tc_max_;
      parent_ = child_;

      idx_ = 0;
      scale_--;
      scale_exp2_ = half;
      idx_ = (t_center.x > t_min_) | 
          ((t_center.y > t_min_) << 1) | ((t_center.z > t_min_) << 2);

      pos_.x += scale_exp2_ * bool(idx_ & 1);
      pos_.y += scale_exp2_ * bool(idx_ & 2);
      pos_.z += scale_exp2_ * bool(idx_ & 4);

      t_max_ = tv_max;
      child_ = NULL;
    }

    /*
     * Returns the next leaf along the ray direction.
     */

    std::tuple<float, float, float> next() {

      if(state_ == ADVANCE) advance_ray();
      else if (state_ == FINISHED) return std::make_tuple(-1.f, -1.f, -1.f);

      while (scale_ < CAST_STACK_DEPTH) {
        t_corner_ = pos_ * t_coef_ - t_bias_;
        tc_max_ = fminf(fminf(t_corner_.x, t_corner_.y), t_corner_.z);

        child_ = parent_->child(idx_ ^ octant_mask_ ^ 7);

        if (scale_ == min_scale_ && child_ != NULL){
          state_ = ADVANCE;
          return std::make_tuple(t_min_ * map_.dim_ /voxelSize_, 
              t_min_ * map_.dim_ /voxelSize_,
              stack[CAST_STACK_DEPTH-1].t_max * map_.dim_ /voxelSize_);
        } else if (child_ != NULL && t_min_ <= t_max_){  // If the child is valid, descend the tree hierarchy.
          descend();
          continue;
        }
        advance_ray();
      }
      return std::make_tuple(-1.f, -1.f, -1.f);
    }

  private:
    struct stack_entry {
      int scale;
      Node<T> * parent;
      float t_max;
    };
    
    typedef enum STATE {
      INIT,
      ADVANCE,
      FINISHED
    } STATE;

    const Octree<T>& map_;
    float voxelSize_; 
    float3 origin_;
    float3 direction_;
    float3 t_coef_;
    float3 t_bias_;
    struct stack_entry stack[CAST_STACK_DEPTH];
    Node<T> * parent_;
    Node<T> * child_;
    int idx_;
    float3 pos_;
    int scale;
    int min_scale_;
    float scale_exp2_;
    float t_min_;
    float t_max_;
    float tc_max_;
    float3 t_corner_;
    float h_;
    int octant_mask_;
    int scale_;
    STATE state_;
};

template <typename T>
class leaf_iterator {

  public:

  leaf_iterator(const Octree<T>& m): map_(m){
    state_ = BRANCH_NODES;
    last = 0;
  };

  std::tuple<int3, int, typename Octree<T>::compute_type> next() {
    switch(state_) {
      case BRANCH_NODES:
        if(last < map_.nodes_buffer_.size()) {
          Node<T>* n = map_.nodes_buffer_[last++];
          return std::make_tuple(make_int3(unpack_morton(n->code)), 
                                 n->side, n->value_[0]);
        } else {
          last = 0;
          state_ = LEAF_NODES; 
          return next();
        }
        break;
      case LEAF_NODES:
        if(last < map_.block_memory_.size()) {
          VoxelBlock<T>* n = map_.block_memory_[last++];
          return std::make_tuple(make_int3(unpack_morton(n->code)), 
              int(VoxelBlock<T>::side), n->value_[0]); 
              /* the above int init required due to odr-use of static member */
        } else {
          last = 0;
          state_ = FINISHED; 
          return std::make_tuple(make_int3(-1), -1, Octree<T>::traits_type::empty());
        }
        break;
      case FINISHED:
          break;
    }
  }

  private:
  typedef enum ITER_STATE {
    BRANCH_NODES,
    LEAF_NODES,
    FINISHED
  } ITER_STATE;

  const Octree<T>& map_;
  ITER_STATE state_;
  size_t last;
};
#endif // OCTREE_H
