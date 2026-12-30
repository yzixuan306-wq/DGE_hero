#include "exiter.hpp"

#include <atomic>
#include <csignal>
#include <stdexcept>

namespace tools
{
static_assert(
  std::atomic<bool>::is_always_lock_free,
  "tools::Exiter requires lock-free std::atomic<bool> for async-signal-safe SIGINT handling");

std::atomic<bool> exit_{false};
bool exiter_inited_ = false;

Exiter::Exiter()
{
  if (exiter_inited_) throw std::runtime_error("Multiple Exiter instances!");
  std::signal(SIGINT, [](int) { exit_.store(true, std::memory_order_relaxed); });
  exiter_inited_ = true;
}

bool Exiter::exit() const { return exit_.load(std::memory_order_relaxed); }

}  // namespace tools