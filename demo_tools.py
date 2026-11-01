# """
# Quick verification demo for agent/tools.py.
# Run this script to test valid executions, output extraction, and security blocking:
#     python demo_tools.py
# """

# import pandas as pd
# from agent.tools import execute_code, validate_code_safety


# def run_checks():
#     print("=" * 65)
#     print("  TESTING AGENT TOOLS (SAFE CODE EXECUTION SANDBOX)")
#     print("=" * 65)

#     # Sample DataFrame
#     df = pd.DataFrame({
#         "item": ["Laptop", "Keyboard", "Mouse", "Monitor", "Headphones"],
#         "category": ["Electronics", "Accessories", "Accessories", "Electronics", "Accessories"],
#         "sales": [1200.0, 75.0, 25.0, 300.0, 50.0],
#         "in_stock": [True, True, True, False, True]
#     })
#     print(f"\n[INFO] Active DataFrame Loaded: {df.shape[0]} rows, {df.shape[1]} columns\n")

#     # 1. Valid Analytical Query (result_df + stdout + fig + result)
#     print("Test 1: Valid Analytical Query (Filter + Aggregation + Chart)")
#     query_code = """
# import plotly.express as px

# # Filter items with sales > $50
# result_df = df[df['sales'] > 50].sort_values(by='sales', ascending=False)
# print(f"Filtered to {len(result_df)} high-value items.")

# # Create chart
# fig = px.bar(result_df, x='item', y='sales', color='category', title='Top Items by Sales')
# result = float(result_df['sales'].sum())
# """
#     res1 = execute_code(query_code, df=df)
#     print(f"  Status: {'[PASS] SUCCESS' if res1.success else '[FAIL] FAILED'}")
#     print(f"  Execution Time: {res1.execution_time:.4f}s")
#     print(f"  Captured stdout: {res1.stdout.strip()}")
#     print(f"  Captured scalar result: ${res1.result}")
#     print(f"  Captured Figure: {'Yes (' + res1.fig.layout.title.text + ')' if res1.fig else 'No'}")
#     print(f"  Captured DataFrame:\n{res1.result_df[['item', 'category', 'sales']].to_string(index=False)}")
#     print("-" * 65)

#     # 2. Security Test: Unauthorized Module Import
#     print("\nTest 2: Security Block (Forbidden 'import os')")
#     bad_code_1 = "import os\nos.system('echo test')"
#     res2 = execute_code(bad_code_1, df=df)
#     is_blocked_1 = (not res2.success) and ("Security Violation" in str(res2.error))
#     print(f"  Status: {'[PASS] Execution Blocked (Expected)' if is_blocked_1 else '[FAIL] Execution Allowed'}")
#     print(f"  Security Error: {res2.error}")
#     print("-" * 65)

#     # 3. Security Test: Dangerous Builtin Call
#     print("\nTest 3: Security Block (Dangerous 'open()' Call)")
#     bad_code_2 = "with open('secret.txt', 'w') as f:\n    f.write('leak')"
#     res3 = execute_code(bad_code_2, df=df)
#     is_blocked_2 = (not res3.success) and ("Security Violation" in str(res3.error))
#     print(f"  Status: {'[PASS] Execution Blocked (Expected)' if is_blocked_2 else '[FAIL] Execution Allowed'}")
#     print(f"  Security Error: {res3.error}")
#     print("-" * 65)

#     # 4. Error Recovery Test: Runtime Exception (KeyError)
#     print("\nTest 4: Runtime Error Handling (KeyError)")
#     error_code = "result_df = df['non_existent_column'] * 2"
#     res4 = execute_code(error_code, df=df)
#     print(f"  Status: {'[PASS] Handled Gracefully' if not res4.success else '[FAIL] Did not raise'}")
#     print(f"  Error Message: {res4.error}")
#     print("-" * 65)

#     # 5. Dataset Immutability Test
#     print("\nTest 5: Dataset Immutability Check")
#     cols_before = list(df.columns)
#     mutate_code = "df['temp_mutated_col'] = 9999"
#     execute_code(mutate_code, df=df)
#     cols_after = list(df.columns)
#     is_safe = (cols_before == cols_after) and ("temp_mutated_col" not in df.columns)
#     print(f"  Did caller's DataFrame get mutated?: {'[FAIL] YES (Corrupted)' if not is_safe else '[PASS] NO (Protected)'}")
#     print("=" * 65)
#     print("  ALL AGENT TOOLS TESTS PASSED SUCCESSFULLY!")
#     print("=" * 65)


# if __name__ == "__main__":
#     run_checks()
import pandas as pd
from agent.tools import execute_code

df = pd.DataFrame({"product": ["A", "B", "C"], "sales": [100, 250, 300]})

    # Test execution
res = execute_code("result_df = max(df[df['sales']])", df=df)

print("Success:", res.success)
print(res.result_df)