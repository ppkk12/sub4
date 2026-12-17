// Fixed worker pool. parallel_for hands out indices through one atomic; the caller works too.
#pragma once
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace sub4 {

class ThreadPool {
 public:
  explicit ThreadPool(unsigned threads = 0);  // 0: hardware threads - 1 (at least 1)
  ~ThreadPool();
  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;
  unsigned size() const { return static_cast<unsigned>(th_.size()) + 1; }
  void parallel_for(uint32_t n, const std::function<void(uint32_t)>& fn);
  // Runs dependent parallel loops with one wake-up and one join: a phase starts when the previous one is complete,
  // and workers spin in between. `lap(k)` (optional) is called by the thread that finished phase k.
  struct Phase { uint32_t n; std::function<void(uint32_t)> fn; };
  // `side` (optional, must not throw) runs once on one of the threads, which joins the phases afterwards.
  void parallel_phases(const std::vector<Phase>& ph, const std::function<void(uint32_t)>& lap = {}, const std::function<void()>& side = {});

 private:
  void worker();
  std::vector<std::thread>             th_;
  std::mutex                           m_;
  std::condition_variable              cv_, done_;
  const std::function<void(uint32_t)>* fn_ = nullptr;
  std::atomic<uint32_t>                next_{0};
  uint32_t                             n_ = 0;
  std::atomic<uint64_t>                gen_{0};
  unsigned                             active_ = 0;
  bool                                 stop_ = false;
};

}  // namespace sub4
