"""Replication: train a SECOND library on different training tasks, then test it
on the same 60 test tasks. If library B also beats the baseline, the result is
not just one lucky library."""
from run_baseline import main as test
from train_library import main as train

if __name__ == "__main__":
    train(train_seeds=range(140, 180), lib_path="library_store_b", log_name="train_log_b.csv")
    test(start=0, n_tasks=60, out_name="with_library_b.csv", library_path="library_store_b")
