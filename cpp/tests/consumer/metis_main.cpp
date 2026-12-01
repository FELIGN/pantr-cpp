// A consumer of an installed pantr's METIS provider: partitions a path of four cells into two parts
// through pantr::metis::Partitioner, and exits non-zero unless both parts are non-empty.
#include <pantr/partition/coupling_graph.hpp>
#include <pantr/partition/partition_graph.hpp>
#include <pantr/providers/metis/partitioner.hpp>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <span>
#include <vector>

int main() {
  namespace pp = pantr::partition;
  // The path 0 - 1 - 2 - 3, in CSR form, unit edge and vertex weights.
  const pp::CouplingGraph path(4, {0, 1, 3, 5, 6}, {1, 0, 2, 1, 3, 2}, {1, 1, 1, 1, 1, 1},
                               {1.0, 1.0, 1.0, 1.0});
  const pp::GraphPartition result =
      pp::partition_graph(path, 2, std::nullopt, pantr::metis::Partitioner{});
  const std::span<const std::int32_t> owner = result.partition.cell_owner();
  std::vector<int> count(2, 0);
  for (const std::int32_t o : owner) {
    if (o < 0 || o > 1) {
      std::fprintf(stderr, "FAILED: owner %d outside [0, 2)\n", static_cast<int>(o));
      return 1;
    }
    ++count[static_cast<std::size_t>(o)];
  }
  if (owner.size() != 4 || count[0] == 0 || count[1] == 0) {
    std::fprintf(stderr, "FAILED: parts of sizes %d and %d over %zu cells\n", count[0], count[1],
                 owner.size());
    return 1;
  }
  std::printf("metis consumer ok: parts of sizes %d and %d\n", count[0], count[1]);
  return 0;
}
