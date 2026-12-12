#pragma once
#include "traits.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>

namespace narf {

// Fixed-capacity exceptions to a common value. Entries are absolute weights,
// ordered by the Eigen column-major offset, so overlapping variations from
// two particles are multiplied before computing a delta.
struct SparseEntry {
  std::size_t index;
  double value;
};

template <int Capacity, int... Dims> class SparseTensor {
  static_assert(Capacity > 0 && ((Dims > 0) && ...));
  std::array<SparseEntry, Capacity> entries_{};
  std::size_t count_ = 0;
  double base_ = 1.0;

public:
  using Dense = Eigen::TensorFixedSize<double, Eigen::Sizes<Dims...>>;
  using Scalar = double;

  void setConstant(double x) {
    base_ = x;
    count_ = 0;
  }
  double baseline() const { return base_; }
  std::size_t count() const { return count_; }
  const SparseEntry *entries() const { return entries_.data(); }

  template <typename... Indices> double &operator()(Indices... indices) {
    static_assert(sizeof...(Indices) == sizeof...(Dims));
    std::size_t index = 0, stride = 1;
    auto add = [&](int i, int n) {
      if (i < 0 || i >= n)
        throw std::out_of_range("Invalid sparse tensor index");
      index += stride * i;
      stride *= n;
    };
    (add(indices, Dims), ...);
    std::size_t pos = count_;
    while (pos && entries_[pos - 1].index >= index)
      --pos;
    if (pos < count_ && entries_[pos].index == index)
      return entries_[pos].value;
    if (count_ == Capacity)
      throw std::length_error("Sparse tensor capacity exceeded");
    for (auto j = count_; j > pos; --j)
      entries_[j] = entries_[j - 1];
    ++count_;
    entries_[pos] = {index, base_};
    return entries_[pos].value;
  }

  friend SparseTensor operator*(double scale, SparseTensor x) {
    x.base_ *= scale;
    for (std::size_t i = 0; i < x.count_; ++i)
      x.entries_[i].value *= scale;
    return x;
  }

  friend SparseTensor operator*(const SparseTensor &a, const SparseTensor &b) {
    SparseTensor result;
    result.base_ = a.base_ * b.base_;
    std::size_t i = 0, j = 0;
    while (i < a.count_ || j < b.count_) {
      if (result.count_ == Capacity)
        throw std::length_error("Sparse product too large");
      const auto ia = i < a.count_ ? a.entries_[i].index : SIZE_MAX;
      const auto ib = j < b.count_ ? b.entries_[j].index : SIZE_MAX;
      const double x = ia <= ib ? a.entries_[i++].value : a.base_;
      const double y = ib <= ia ? b.entries_[j++].value : b.base_;
      result.entries_[result.count_++] = {std::min(ia, ib), x * y};
    }
    return result;
  }

  Dense dense() const {
    Dense out;
    out.setConstant(base_);
    for (std::size_t i = 0; i < count_; ++i)
      out.data()[entries_[i].index] = entries_[i].value;
    return out;
  }
};

template <int Capacity, int... Dims>
struct tensor_traits<SparseTensor<Capacity, Dims...>>
    : tensor_traits<typename SparseTensor<Capacity, Dims...>::Dense> {
  static constexpr bool sparse_weights = true;
};

template <typename T> inline constexpr bool sparse_weights_v = false;
template <int C, int... D>
inline constexpr bool sparse_weights_v<SparseTensor<C, D...>> = true;
} // namespace narf
