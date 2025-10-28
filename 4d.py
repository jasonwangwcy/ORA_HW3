import gurobipy as gp
from gurobipy import GRB
import math
import numpy as np
import matplotlib.pyplot as plt
import time

# --- 輔助函數：計算 log(x) 的分段線性化約束 ---
def add_pwl_log_constraints(m, var, var_name, breakpoints, upper_bound):
    """
    將 log(var) 的分段線性化約束加入 Gurobi 模型中。
    """
    
    a = breakpoints
    m_breaks = len(a)
    m_segments = m_breaks - 1
    
    if a[0] <= 0:
        raise ValueError("Breakpoints must be strictly positive for log function.")

    # 1. 計算斜率 (Slopes)
    slopes = []
    for j in range(m_segments):
        s_j = (math.log(a[j+1]) - math.log(a[j])) / (a[j+1] - a[j])
        slopes.append(s_j)

    # 2. 加入輔助變數 (u_j, w_aux)
    j_range = range(1, m_breaks) 
    u = m.addVars(j_range, vtype=GRB.BINARY, name=f"u_{var_name}")
    w_aux = m.addVars(j_range, lb=0.0, name=f"w_aux_{var_name}")

    # 3. 加入分段線性化約束
    for j in j_range: 
        m.addConstr(-upper_bound * u[j] <= var - a[j], f"C1a_{var_name}_{j}")
        m.addConstr(var - a[j] <= upper_bound * (1 - u[j]), f"C1b_{var_name}_{j}")
        m.addConstr(-upper_bound * u[j] <= w_aux[j], f"C1c_{var_name}_{j}")
        m.addConstr(w_aux[j] <= upper_bound * u[j], f"C1d_{var_name}_{j}")
        m.addConstr(upper_bound * (u[j] - 1) + var <= w_aux[j], f"C1e_{var_name}_{j}")
        m.addConstr(w_aux[j] <= upper_bound * (1 - u[j]) + var, f"C1f_{var_name}_{j}")

    # 4. (iv) u_j >= u_{j-1} (加速計算)
    for j in range(2, m_breaks): 
        m.addConstr(u[j] >= u[j-1], f"C1g_{var_name}_{j}")

    # 5. 建立線性化的目標項
    j_sum_range = range(1, m_segments)
    
    Z_var = (
        math.log(a[0]) + slopes[0] * (var - a[0]) +
        gp.quicksum(
            (slopes[j] - slopes[j-1]) * (a[j] * u[j] + var - a[j] - w_aux[j])
            for j in j_sum_range
        )
    )
    return Z_var

# --- 核心實驗執行函式 ---
def run_single_experiment(breakpoints, time_limit=60, mip_gap=0.05):
    """
    執行單次 Gurobi 求解，並返回體積和求解時間。
    """
    
    # 1. 資料定義 (與問題四(b)相同)
    data = [
        (25, 8, 6), (20, 10, 5), (16, 7, 3), 
        (12, 15, 6), (22, 8, 3), (20, 10, 4)
    ]
    n = len(data)
    I = range(n) 
    Pairs = [(i, k) for i in I for k in I if i < k] 

    # 2. 常數定義
    M = sum(max(d) for d in data) + 100 
    DIM_UPPER = 50.0 
    if DIM_UPPER < max(max(d) for d in data) * 2: 
         DIM_UPPER = max(max(d) for d in data) * 2

    try:
        m = gp.Model("BinPacking3D_PWL_Experiment")
        m.setParam('OutputFlag', 0) # 關閉 Gurobi 輸出
        m.setParam('TimeLimit', time_limit) 
        m.setParam('MIPGap', mip_gap) 

        # 3. 變數定義 (省略 C4 和 C5 的細節，但邏輯與 C4b 相同)
        x = m.addVar(name="Bin_L", lb=breakpoints[0], ub=DIM_UPPER)
        y = m.addVar(name="Bin_W", lb=breakpoints[0], ub=DIM_UPPER)
        z = m.addVar(name="Bin_H", lb=breakpoints[0], ub=DIM_UPPER)
        x_i = m.addVars(I, name="x_i", lb=0.0); y_i = m.addVars(I, name="y_i", lb=0.0); z_i = m.addVars(I, name="z_i", lb=0.0)
        l_xi = m.addVars(I, vtype=GRB.BINARY, name="l_xi"); l_yi = m.addVars(I, vtype=GRB.BINARY, name="l_yi"); l_zi = m.addVars(I, vtype=GRB.BINARY, name="l_zi")
        w_xi = m.addVars(I, vtype=GRB.BINARY, name="w_xi"); w_yi = m.addVars(I, vtype=GRB.BINARY, name="w_yi"); w_zi = m.addVars(I, vtype=GRB.BINARY, name="w_zi")
        h_xi = m.addVars(I, vtype=GRB.BINARY, name="h_xi"); h_yi = m.addVars(I, vtype=GRB.BINARY, name="h_yi"); h_zi = m.addVars(I, vtype=GRB.BINARY, name="h_zi")
        L = m.addVars(I, name="L_i", lb=0.0); W = m.addVars(I, name="W_i", lb=0.0); H = m.addVars(I, name="H_i", lb=0.0)
        p_vars = m.addVars(Pairs, 6, vtype=GRB.BINARY, name="p")


        # 4. 約束 C2-C6 (與問題四(b)相同)
        # 旋轉邏輯 C2
        m.addConstrs((l_xi[i] + l_yi[i] + l_zi[i] == 1 for i in I), "C2a")
        m.addConstrs((w_xi[i] + w_yi[i] + w_zi[i] == 1 for i in I), "C2b")
        m.addConstrs((h_xi[i] + h_yi[i] + h_zi[i] == 1 for i in I), "C2c")
        m.addConstrs((l_xi[i] + w_xi[i] + h_xi[i] == 1 for i in I), "C2d")
        m.addConstrs((l_yi[i] + w_yi[i] + h_yi[i] == 1 for i in I), "C2e")
        m.addConstrs((l_zi[i] + w_zi[i] + h_zi[i] == 1 for i in I), "C2f")
        # 旋轉後尺寸 C3
        for i in I:
            p_i, q_i, r_i = data[i]
            m.addConstr(L[i] == p_i*l_xi[i] + q_i*w_xi[i] + r_i*h_xi[i], f"C3a_{i}")
            m.addConstr(W[i] == p_i*l_yi[i] + q_i*w_yi[i] + r_i*h_yi[i], f"C3b_{i}")
            m.addConstr(H[i] == p_i*l_zi[i] + q_i*w_zi[i] + r_i*h_zi[i], f"C3c_{i}")
        # 邊界約束 C4
        m.addConstrs((x_i[i] + L[i] <= x for i in I), "C4a")
        m.addConstrs((y_i[i] + W[i] <= y for i in I), "C4b")
        m.addConstrs((z_i[i] + H[i] <= z for i in I), "C4c")
        # 非重疊約束 C5 & C6
        for i, k in Pairs:
            p = [p_vars[i, k, j] for j in range(6)] 
            m.addConstr(x_i[i] + L[i] <= x_i[k] + M * (1 - p[0]), f"C5_1_{i}{k}")
            m.addConstr(x_i[k] + L[k] <= x_i[i] + M * (1 - p[1]), f"C5_2_{i}{k}")
            m.addConstr(y_i[i] + W[i] <= y_i[k] + M * (1 - p[2]), f"C5_3_{i}{k}")
            m.addConstr(y_i[k] + W[k] <= y_i[i] + M * (1 - p[3]), f"C5_4_{i}{k}")
            m.addConstr(z_i[i] + H[i] <= z_i[k] + M * (1 - p[4]), f"C5_5_{i}{k}")
            m.addConstr(z_i[k] + H[k] <= z_i[i] + M * (1 - p[5]), f"C5_6_{i}{k}")
            m.addConstr(gp.quicksum(p[j] for j in range(6)) >= 1, f"C6_separate_{i}{k}")

        # 5. 設定目標函數 C1
        Z_x = add_pwl_log_constraints(m, x, "x", breakpoints, DIM_UPPER)
        Z_y = add_pwl_log_constraints(m, y, "y", breakpoints, DIM_UPPER)
        Z_z = add_pwl_log_constraints(m, z, "z", breakpoints, DIM_UPPER)
        m.setObjective(Z_x + Z_y + Z_z, GRB.MINIMIZE)

        # 6. 執行最佳化
        start_time = time.time()
        m.optimize()
        end_time = time.time()
        
        solve_time = end_time - start_time
        
        # 7. 回傳結果
        if m.Status == GRB.OPTIMAL or m.Status == GRB.TIME_LIMIT or m.Status == GRB.MIP_GAP:
            final_vol = x.X * y.X * z.X
            return final_vol, solve_time
        else:
            return float('inf'), solve_time
            
    except Exception as e:
        # print(f"運行失敗: {e}") # 為了報告輸出簡潔，這裡只返回 inf
        return float('inf'), 0


# --- 主實驗區塊 ---
if __name__ == "__main__":
    
    # 1. 實驗設計：定義不同密度的斷點組
    base_min = 0.1
    base_max = 50.0
    
    # 測試解析度：從 3 個斷點到 16 個斷點
    breakpoint_counts = [3, 5, 8, 12, 16] 
    
    results = {
        'count': [],
        'volume': [],
        'time': []
    }

    print("--- 開始執行 PWL 解析度實驗 (問題 4(d)) ---")
    print("斷點數 | 體積 (V) | 求解時間 (s)")
    print("-" * 30)

    for count in breakpoint_counts:
        # 創建均勻分佈的斷點
        new_breakpoints = np.linspace(base_min, base_max, count).tolist()
        
        # 執行並記錄結果 (容許 5% 的 gap，最長 60 秒)
        volume, solve_time = run_single_experiment(new_breakpoints, time_limit=60, mip_gap=0.05)
        
        print(f"{count:^8} | {volume:.4f} | {solve_time:.4f}")
        
        results['count'].append(count)
        results['volume'].append(volume)
        results['time'].append(solve_time)


    # 2. 繪製圖表 (Figure) - 這是報告中需要展示的圖
    
    plt.figure(figsize=(12, 5))

    # 圖 4(d)-i: 斷點數量 vs 體積 (解的品質)
    plt.subplot(1, 2, 1)
    # 講義最佳解體積 5880
    plt.axhline(y=5880, color='g', linestyle='--', linewidth=0.8, label='Reference Volume (5880)')
    plt.plot(results['count'], results['volume'], marker='o', linestyle='-', color='b')
    plt.title('Figure 4(d)-i: Breakpoint Count vs. Solution Quality (Volume)')
    plt.xlabel('Number of Breakpoints (Resolution)')
    plt.ylabel('Final Volume (Unit^3)')
    plt.legend()
    plt.grid(True, alpha=0.6)
    
    # 圖 4(d)-ii: 斷點數量 vs 求解時間
    plt.subplot(1, 2, 2)
    plt.plot(results['count'], results['time'], marker='s', linestyle='--', color='r')
    plt.title('Figure 4(d)-ii: Breakpoint Count vs. Time Spent')
    plt.xlabel('Number of Breakpoints (Resolution)')
    plt.ylabel('Gurobi Solve Time (seconds)')
    plt.grid(True, alpha=0.6)
    
    plt.suptitle('Experiment on Piecewise Linearization Resolution', fontsize=14)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()