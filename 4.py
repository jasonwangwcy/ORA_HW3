import gurobipy as gp
from gurobipy import GRB
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import math
import numpy as np

def plot_3d_packing(results):
    
    if not results:
        print("沒有結果可以繪圖。")
        return

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    # 大箱子 (Bin) 尺寸
    L_bin, W_bin, H_bin = results['Bin']
    
    # 紙箱數量
    n = len(results['x_i'])
    colors = plt.cm.get_cmap('Spectral', n) # 選擇一種色系，為每個紙箱分配顏色

    # 繪製每個紙箱
    for i in range(n):
        # 紙箱的起始點
        x_start, y_start, z_start = results['x_i'][i], results['y_i'][i], results['z_i'][i]
        # 紙箱的尺寸 (旋轉後)
        Lx, Wy, Hz = results['L'][i], results['W'][i], results['H'][i]
        # 建立頂點座標
        verts = np.array([
            (x_start, y_start, z_start),
            (x_start + Lx, y_start, z_start),
            (x_start + Lx, y_start + Wy, z_start),
            (x_start, y_start + Wy, z_start),
            (x_start, y_start, z_start + Hz),
            (x_start + Lx, y_start, z_start + Hz),
            (x_start + Lx, y_start + Wy, z_start + Hz),
            (x_start, y_start + Wy, z_start + Hz)
        ])
        
        # 定義 12 條邊
        edges = [
            (0, 1), (1, 2), (2, 3), (3, 0),  # 底面
            (4, 5), (5, 6), (6, 7), (7, 4),  # 頂面
            (0, 4), (1, 5), (2, 6), (3, 7)   # 垂直邊
        ]

        # 繪製邊
        for e in edges:
            ax.plot(verts[[e[0], e[1]], 0], verts[[e[0], e[1]], 1], verts[[e[0], e[1]], 2], 
                    color=colors(i), linewidth=1.5)
            
        # 標註紙箱名稱
        ax.text(x_start + Lx/2, y_start + Wy/2, z_start + Hz + 1, 
                chr(65 + i), color='black', fontsize=10, ha='center', va='center')


    # 繪製大箱子的邊界 (虛線)
    bin_verts = np.array([
        (0, 0, 0), (L_bin, 0, 0), (L_bin, W_bin, 0), (0, W_bin, 0),
        (0, 0, H_bin), (L_bin, 0, H_bin), (L_bin, W_bin, H_bin), (0, W_bin, H_bin)
    ])
    bin_edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),  # 底面
        (4, 5), (5, 6), (6, 7), (7, 4),  # 頂面
        (0, 4), (1, 5), (2, 6), (3, 7)   # 垂直邊
    ]
    for e in bin_edges:
        ax.plot(bin_verts[[e[0], e[1]], 0], bin_verts[[e[0], e[1]], 1], bin_verts[[e[0], e[1]], 2], 
                color='gray', linestyle='--', linewidth=0.5)


    # 設定座標軸
    ax.set_xlabel('X-Coordinate (Length)')
    ax.set_ylabel('Y-Coordinate (Width)')
    ax.set_zlabel('Z-Coordinate (Height)')
    ax.set_xlim(0, L_bin * 1.05)
    ax.set_ylim(0, W_bin * 1.05)
    ax.set_zlim(0, H_bin * 1.05)
    
    ax.set_title(f'3D Bin Packing Result: Volume = {L_bin*W_bin*H_bin:.2f}')
    
    # 調整視角 
    ax.view_init(elev=20, azim=-120) 

    plt.show()

def add_pwl_log_constraints(m, var, var_name, breakpoints, upper_bound):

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
        # (i) -Ub * u_j <= var - a_j <= Ub * (1 - u_j)
        m.addConstr(-upper_bound * u[j] <= var - a[j], f"C1a_{var_name}_{j}")
        m.addConstr(var - a[j] <= upper_bound * (1 - u[j]), f"C1b_{var_name}_{j}")
        
        # (ii) -Ub * u_j <= w_aux_j <= Ub * u_j
        m.addConstr(-upper_bound * u[j] <= w_aux[j], f"C1c_{var_name}_{j}")
        m.addConstr(w_aux[j] <= upper_bound * u[j], f"C1d_{var_name}_{j}")
        
        # (iii) Ub*(u_j-1) + var <= w_aux_j <= Ub*(1-u_j) + var
        m.addConstr(upper_bound * (u[j] - 1) + var <= w_aux[j], f"C1e_{var_name}_{j}")
        m.addConstr(w_aux[j] <= upper_bound * (1 - u[j]) + var, f"C1f_{var_name}_{j}")

    # (iv) u_j >= u_{j-1} (加速計算)
    for j in range(2, m_breaks): 
        m.addConstr(u[j] >= u[j-1], f"C1g_{var_name}_{j}")

    # 4. 建立線性化的目標項
    j_sum_range = range(1, m_segments)
    
    Z_var = (
        math.log(a[0]) + slopes[0] * (var - a[0]) +
        gp.quicksum(
            (slopes[j] - slopes[j-1]) * (a[j] * u[j] + var - a[j] - w_aux[j])
            for j in j_sum_range
        )
    )
    return Z_var

def solve_bin_packing():
    
    # --- 1. 資料定義 ---
    data = [
        (25, 8, 6),   # Carton A
        (20, 10, 5),  # Carton B
        (16, 7, 3),   # Carton C
        (12, 15, 6),  # Carton D
        (22, 8, 3),   # Carton E
        (20, 10, 4)   # Carton F
    ]
    n = len(data)
    I = range(n) 
    Pairs = [(i, k) for i in I for k in I if i < k] 

    # --- 2. 常數定義 ---
    M = sum(max(d) for d in data) + 100 
    DIM_UPPER = 50.0 
    breakpoints = [0.1, 5.0, 15.0, 25.0, 35.0, DIM_UPPER]

    # --- 3. 建立模型 ---
    m = gp.Model("BinPacking3D_MILP")

    # --- 4. 加入決策變數 ---
    
    # (1) 大箱子尺寸 (x, y, z)
    x = m.addVar(name="Bin_L", lb=0.1, ub=DIM_UPPER)
    y = m.addVar(name="Bin_W", lb=0.1, ub=DIM_UPPER)
    z = m.addVar(name="Bin_H", lb=0.1, ub=DIM_UPPER)

    # (2) 紙箱位置 (x_i, y_i, z_i)
    x_i = m.addVars(I, name="x_i", lb=0.0)
    y_i = m.addVars(I, name="y_i", lb=0.0)
    z_i = m.addVars(I, name="z_i", lb=0.0)

    # (3) 紙箱旋轉變數 (C2)
    l_xi = m.addVars(I, vtype=GRB.BINARY, name="l_xi"); l_yi = m.addVars(I, vtype=GRB.BINARY, name="l_yi"); l_zi = m.addVars(I, vtype=GRB.BINARY, name="l_zi")
    w_xi = m.addVars(I, vtype=GRB.BINARY, name="w_xi"); w_yi = m.addVars(I, vtype=GRB.BINARY, name="w_yi"); w_zi = m.addVars(I, vtype=GRB.BINARY, name="w_zi")
    h_xi = m.addVars(I, vtype=GRB.BINARY, name="h_xi"); h_yi = m.addVars(I, vtype=GRB.BINARY, name="h_yi"); h_zi = m.addVars(I, vtype=GRB.BINARY, name="h_zi")
    
    # (4) 旋轉後的尺寸 (C3) - 這是輔助變數
    L = m.addVars(I, name="L_i", lb=0.0)
    W = m.addVars(I, name="W_i", lb=0.0)
    H = m.addVars(I, name="H_i", lb=0.0)

    # (5) 非重疊 (C5/C6) - 引入 6 個二元變數 p1 到 p6。索引為 (i, k, j)
    # i, k 是紙箱配對，j 是方向 (0到5)
    p_vars = m.addVars(Pairs, 6, vtype=GRB.BINARY, name="p")


    # --- 5. 加入約束條件 ---

    # C2：旋轉邏輯約束 (確保 p, q, r 邊和 X, Y, Z 軸一一對應)
    m.addConstrs((l_xi[i] + l_yi[i] + l_zi[i] == 1 for i in I), "C2a_p_axis")
    m.addConstrs((w_xi[i] + w_yi[i] + w_zi[i] == 1 for i in I), "C2b_q_axis")
    m.addConstrs((h_xi[i] + h_yi[i] + h_zi[i] == 1 for i in I), "C2c_r_axis")
    m.addConstrs((l_xi[i] + w_xi[i] + h_xi[i] == 1 for i in I), "C2d_X_align")
    m.addConstrs((l_yi[i] + w_yi[i] + h_yi[i] == 1 for i in I), "C2e_Y_align")
    m.addConstrs((l_zi[i] + w_zi[i] + h_zi[i] == 1 for i in I), "C2f_Z_align")

    # C3：旋轉後尺寸 (連接 p,q,r 到 L,W,H)
    for i in I:
        p_i, q_i, r_i = data[i]
        m.addConstr(L[i] == p_i*l_xi[i] + q_i*w_xi[i] + r_i*h_xi[i], f"C3a_Dim_L_{i}")
        m.addConstr(W[i] == p_i*l_yi[i] + q_i*w_yi[i] + r_i*h_yi[i], f"C3b_Dim_W_{i}")
        m.addConstr(H[i] == p_i*l_zi[i] + q_i*w_zi[i] + r_i*h_zi[i], f"C3c_Dim_H_{i}")

    # C4：邊界約束 (紙箱必須在大箱子內)
    m.addConstrs((x_i[i] + L[i] <= x for i in I), "C4a_Bound_X")
    m.addConstrs((y_i[i] + W[i] <= y for i in I), "C4b_Bound_Y")
    m.addConstrs((z_i[i] + H[i] <= z for i in I), "C4c_Bound_Z")

    # C5 & C6：非重疊約束 (6 個方向，至少 1 個必須為真)
    for i, k in Pairs:
        # **修正點：正確地從 p_vars 建立一個 p 列表，包含 6 個二元變數**
        p = [p_vars[i, k, j] for j in range(6)] 
        
        # C5_1: i 在 k 左邊 (X-1): x_i + L_i <= x_k + M * (1 - p[0])
        m.addConstr(x_i[i] + L[i] <= x_i[k] + M * (1 - p[0]), f"C5_1_i_left_k_{i}{k}")
        # C5_2: k 在 i 左邊 (X-2): x_k + L_k <= x_i + M * (1 - p[1])
        m.addConstr(x_i[k] + L[k] <= x_i[i] + M * (1 - p[1]), f"C5_2_k_left_i_{i}{k}")
        
        # C5_3: i 在 k 後邊 (Y-1): y_i + W_i <= y_k + M * (1 - p[2])
        m.addConstr(y_i[i] + W[i] <= y_i[k] + M * (1 - p[2]), f"C5_3_i_back_k_{i}{k}")
        # C5_4: k 在 i 後邊 (Y-2): y_k + W_k <= y_i + M * (1 - p[3])
        m.addConstr(y_i[k] + W[k] <= y_i[i] + M * (1 - p[3]), f"C5_4_k_back_i_{i}{k}")
        
        # C5_5: i 在 k 下方 (Z-1): z_i + H_i <= z_k + M * (1 - p[4])
        m.addConstr(z_i[i] + H[i] <= z_i[k] + M * (1 - p[4]), f"C5_5_i_below_k_{i}{k}")
        # C5_6: k 在 i 下方 (Z-2): z_k + H_k <= z_i + M * (1 - p[5])
        m.addConstr(z_i[k] + H[k] <= z_i[i] + M * (1 - p[5]), f"C5_6_k_below_i_{i}{k}")
        
        # C6: 必須至少一個方向是分開的 (p1 + p2 + p3 + p4 + p5 + p6 >= 1)
        m.addConstr(gp.quicksum(p[j] for j in range(6)) >= 1, f"C6_separate_{i}{k}")


    # --- 6. 設定目標函數 (C1) ---
    Z_x = add_pwl_log_constraints(m, x, "x", breakpoints, DIM_UPPER)
    Z_y = add_pwl_log_constraints(m, y, "y", breakpoints, DIM_UPPER)
    Z_z = add_pwl_log_constraints(m, z, "z", breakpoints, DIM_UPPER)
    m.setObjective(Z_x + Z_y + Z_z, GRB.MINIMIZE)

    # --- 7. 執行最佳化 ---
    print("\n--- 開始執行 3D 裝箱 MILP 最佳化 ---")
    m.setParam('MIPGap', 0.01) # 設置 1% 的 gap
    m.setParam('TimeLimit', 600) # 限制 600 秒
    m.optimize()

    # --- 8. 印出結果 ---
    results = {}
    if m.Status == GRB.OPTIMAL or m.Status == GRB.TIME_LIMIT:
        print("\n--- 找到最佳或次佳解 ---")
        
        final_L = x.X
        final_W = y.X
        final_H = z.X
        final_Vol = final_L * final_W * final_H
        
        print(f"最佳目標函數值 (Log-Sum): {m.ObjVal:.6f}")
        print("\n--- 大箱子 (Bin) 尺寸 ---")
        print(f"  長 (L/x): {final_L:.4f}")
        print(f"  寬 (W/y): {final_W:.4f}")
        print(f"  高 (H/z): {final_H:.4f}")
        print(f"  --> 總體積 (Volume): {final_Vol:.4f}")
        
        # 儲存繪圖所需資訊
        results['x_i'] = np.array([x_i[i].X for i in I])
        results['y_i'] = np.array([y_i[i].X for i in I])
        results['z_i'] = np.array([z_i[i].X for i in I])
        results['L'] = np.array([L[i].X for i in I])
        results['W'] = np.array([W[i].X for i in I])
        results['H'] = np.array([H[i].X for i in I])
        results['Bin'] = (final_L, final_W, final_H)

        print("\n--- 紙箱 (Carton) 放置細節 ---")
        print("Carton | (x_i, y_i, z_i)       | Rotated (L_i, W_i, H_i)")
        print("-" * 60)
        for i in I:
            print(f"  {chr(65+i)}    | ({results['x_i'][i]:5.2f}, {results['y_i'][i]:5.2f}, {results['z_i'][i]:5.2f}) | ({results['L'][i]:5.2f}, {results['W'][i]:5.2f}, {results['H'][i]:5.2f})")

        return results
            
    else:
        print("\n--- 找不到最佳解或超過時間限制 ---")
        print(f"Gurobi 結束狀態: {m.Status}")
        return None

if __name__ == "__main__":
    solve_bin_packing()
    results = solve_bin_packing()

    if results:
        # 執行 (c) 繪圖
        plot_3d_packing(results)