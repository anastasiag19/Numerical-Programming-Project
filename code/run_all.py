"""run_all.py -- reproduces every number, table and figure in the report (deterministic)."""
import time
import generate_data
import lunge_model
import experiments

if __name__ == "__main__":
    t0 = time.time()
    lunge_model_check = None
    generate_data.main()
    experiments.main()
    print(f"TOTAL run time: {time.time() - t0:.0f} s")
