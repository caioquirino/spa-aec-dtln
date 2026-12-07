#pragma once
#include <algorithm>
#include <cstddef>
#include <cstring>
#include <vector>

namespace dtln {

// Fixed-capacity FIFO of floats. Never allocates after construction; on overflow the
// oldest samples are dropped.
class Fifo {
 public:
  explicit Fifo(size_t capacity) : buf_(capacity) {}
  size_t size() const { return tail_ - head_; }
  const float* data() const { return buf_.data() + head_; }
  void push(const float* p, size_t n) {
    if (n >= buf_.size()) {  // keep only the newest `capacity` samples
      std::memcpy(buf_.data(), p + (n - buf_.size()), buf_.size() * sizeof(float));
      head_ = 0;
      tail_ = buf_.size();
      return;
    }
    if (tail_ + n > buf_.size()) {
      std::memmove(buf_.data(), buf_.data() + head_, size() * sizeof(float));
      tail_ -= head_;
      head_ = 0;
    }
    if (tail_ + n > buf_.size()) {  // still full: drop oldest
      const size_t drop = tail_ + n - buf_.size();
      std::memmove(buf_.data(), buf_.data() + drop, (tail_ - drop) * sizeof(float));
      tail_ -= drop;
    }
    std::memcpy(buf_.data() + tail_, p, n * sizeof(float));
    tail_ += n;
  }
  void pop(size_t n) {
    head_ += std::min(n, size());
    if (head_ == tail_) head_ = tail_ = 0;
  }

 private:
  std::vector<float> buf_;
  size_t head_ = 0, tail_ = 0;
};

}  // namespace dtln
