"""Overnight batch (about 70-90 min):
  C = library A + library B merged through the v2 curator (no model calls), then tested
  D = a fresh library trained on A's training tasks (100-139) with the v2 curator, then tested
Compare afterwards with:
  python compare.py baseline_v2.csv,baseline_v2_more.csv with_library_c.csv
  python compare.py baseline_v2.csv,baseline_v2_more.csv with_library_d.csv
"""
from merge_libraries import merge
from run_baseline import main as test
from train_library import main as train

if __name__ == "__main__":
    merge(["library_store", "library_store_b"], out="library_store_c")
    test(start=0, n_tasks=60, out_name="with_library_c.csv", library_path="library_store_c")
    train(train_seeds=range(100, 140), lib_path="library_store_d",
          log_name="train_log_d.csv", curated=True)
    test(start=0, n_tasks=60, out_name="with_library_d.csv", library_path="library_store_d")
    print("\nALL DONE. Run compare.py for C and D.")
