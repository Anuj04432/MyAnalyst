import pandas as pd
from agent.tools import execute_code

df = pd.DataFrame({"product": ["A", "B", "C"], "sales": [100, 250, 300]})

code = "result_df = df['sales'].mean()"
res = execute_code(code, df=df)
print("Success:", res.success)
print("Error:", res.error)
print("Result_df:", res.result_df)
print("Result (Scalar):", res.result)
