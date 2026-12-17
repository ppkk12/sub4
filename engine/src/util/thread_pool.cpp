#include "util/thread_pool.h"

#include <immintrin.h>

namespace sub4 {

ThreadPool::ThreadPool(unsigned threads) {
  if (!threads) threads = std::max(2u, std::thread::hardware_concurrency()) - 1;
  for (unsigned i = 1; i < threads; ++i) th_.emplace_back([this] { worker(); });
}

ThreadPool::~ThreadPool() {
  { std::lock_guard<std::mutex> l(m_); stop_ = true; ++gen_; }
  cv_.notify_all();
  for (auto& t : th_) t.join();
}

void ThreadPool::worker() {
  uint64_t seen = 0;
  for (;;) {
    for (int i = 0; i < 2000 && gen_.load(std::memory_order_acquire) == seen; ++i) _mm_pause();
    const std::function<void(uint32_t)>* fn;
    uint32_t n;
    {
      std::unique_lock<std::mutex> l(m_);
      cv_.wait(l, [&] { return gen_.load() != seen; });
      seen = gen_.load();
      if (stop_) return;
      fn = fn_;
      n = n_;
      if (!fn) continue;  // woke up after the job had already finished
      ++active_;
    }
    for (uint32_t i; (i = next_.fetch_add(1)) < n;) (*fn)(i);
    { std::lock_guard<std::mutex> l(m_); if (--active_ == 0) done_.notify_all(); }
  }
}

void ThreadPool::parallel_for(uint32_t n, const std::function<void(uint32_t)>& fn) {
  if (n == 0) return;
  if (n == 1 || th_.empty()) { for (uint32_t i = 0; i < n; ++i) fn(i); return; }
  { std::lock_guard<std::mutex> l(m_); fn_ = &fn; n_ = n; next_ = 0; ++gen_; }
  cv_.notify_all();
  for (uint32_t i; (i = next_.fetch_add(1)) < n;) fn(i);
  std::unique_lock<std::mutex> l(m_);
  done_.wait(l, [&] { return active_ == 0; });
  fn_ = nullptr;
}

void ThreadPool::parallel_phases(const std::vector<Phase>& ph, const std::function<void(uint32_t)>& lap, const std::function<void()>& side) {
  struct alignas(64) Count { std::atomic<uint32_t> next{0}, done{0}; };
  std::vector<Count> c(ph.size());
  parallel_for(size(), [&](uint32_t t) {
    if (t == 0 && side) side();
    for (uint32_t k = 0; k < ph.size(); ++k) {
      for (uint32_t i; (i = c[k].next.fetch_add(1)) < ph[k].n;) {
        ph[k].fn(i);
        if (lap && c[k].done.load() + 1 == ph[k].n) lap(k);
        c[k].done.fetch_add(1);
      }
      for (int spin = 0; c[k].done.load(std::memory_order_acquire) < ph[k].n;)
        if (++spin < 4000) _mm_pause(); else std::this_thread::yield();
    }
  });
}

}  // namespace sub4
