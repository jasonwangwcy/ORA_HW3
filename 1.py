import gurobipy as gp
from gurobipy import GRB
import matplotlib.pyplot as plt

def solve_facility_location():
    """
    使用 Gurobi 求解多設施選址 LP 模型，並回傳結果。
    """
    # --- 1. 定義資料 ---
    n = 3; m = 5
    I = range(n); J = range(m) 
    
    # 現有設施座標 (a, b)
    a = [0, 0, 10, 20, 20]
    b = [0, 20, 10, 0, 20]
    
    # 權重矩陣 W (新 <-> 現有)
    W = [
        [1, 2, 3, 4, 5], 
        [6, 7, 8, 9, 10], 
        [5, 4, 3, 2, 1]   
    ]

    # 權重矩陣 V (新 <-> 新)
    V = [
        [0, 6, 2], 
        [6, 0, 3], 
        [2, 3, 0]   
    ]
    
    pairs = [(i, k) for i in I for k in I if i < k]

    try:
        model = gp.Model("MultiFacilityLocation")

        # --- 2. 加入決策變數 ---
        x = model.addVars(I, name="X", vtype=GRB.CONTINUOUS, lb=-GRB.INFINITY)
        y = model.addVars(I, name="Y", vtype=GRB.CONTINUOUS, lb=-GRB.INFINITY)

        # 線性化所需的輔助變數
        dx_pos = model.addVars(I, J, name="DX_pos", vtype=GRB.CONTINUOUS, lb=0.0)
        dx_neg = model.addVars(I, J, name="DX_neg", vtype=GRB.CONTINUOUS, lb=0.0)
        dy_pos = model.addVars(I, J, name="DY_pos", vtype=GRB.CONTINUOUS, lb=0.0)
        dy_neg = model.addVars(I, J, name="DY_neg", vtype=GRB.CONTINUOUS, lb=0.0)

        dvx_pos = model.addVars(pairs, name="DVX_pos", vtype=GRB.CONTINUOUS, lb=0.0)
        dvx_neg = model.addVars(pairs, name="DVX_neg", vtype=GRB.CONTINUOUS, lb=0.0)
        dvy_pos = model.addVars(pairs, name="DVY_pos", vtype=GRB.CONTINUOUS, lb=0.0)
        dvy_neg = model.addVars(pairs, name="DVY_neg", vtype=GRB.CONTINUOUS, lb=0.0)

        # --- 3. 設定目標函數 ---
        obj1 = gp.quicksum(
            W[i][j] * (dx_pos[i,j] + dx_neg[i,j] + dy_pos[i,j] + dy_neg[i,j])
            for i in I for j in J
        )
        obj2 = gp.quicksum(
            V[i][k] * (dvx_pos[i,k] + dvx_neg[i,k] + dvy_pos[i,k] + dvy_neg[i,k])
            for (i,k) in pairs
        )
        model.setObjective(obj1 + obj2, GRB.MINIMIZE)

        # --- 4. 加入約束條件 ---
        # A. W 矩陣線性化約束 (X 座標)
        model.addConstrs((x[i] - a[j] == dx_pos[i,j] - dx_neg[i,j]) for i in I for j in J)
        # B. W 矩陣線性化約束 (Y 座標)
        model.addConstrs((y[i] - b[j] == dy_pos[i,j] - dy_neg[i,j]) for i in I for j in J)
        # C. V 矩陣線性化約束 (X 座標)
        model.addConstrs((x[i] - x[k] == dvx_pos[i,k] - dvx_neg[i,k]) for (i,k) in pairs)
        # D. V 矩陣線性化約束 (Y 座標)
        model.addConstrs((y[i] - y[k] == dvy_pos[i,k] - dvy_neg[i,k]) for (i,k) in pairs)

        # --- 5. 執行最佳化 ---
        model.optimize()

        # --- 6. 處理結果 ---
        if model.Status == GRB.OPTIMAL:
            print(f"\n最佳目標函數值 (Total Weighted Distance): {model.ObjVal:.2f}")
            
            # 儲存新設施的座標結果
            x_new = [x[i].X for i in I]
            y_new = [y[i].X for i in I]
            
            print("\n最佳設施地點:")
            for i in I:
                print(f"  新設施 {i+1}: (x = {x_new[i]:.4f}, y = {y_new[i]:.4f})")
            
            return x_new, y_new, a, b

        else:
            print("找不到最佳解或模型狀態非 OPTIMAL。")
            return None, None, a, b

    except gp.GurobiError as e:
        print(f"Gurobi 錯誤: {e}")
        return None, None, a, b
    except Exception as e:
        print(f"發生錯誤: {e}")
        return None, None, a, b

def plot_locations(x_new, y_new, a, b):
    """
    繪製設施選址結果的 X-Y 座標圖。
    """
    if x_new is None:
        print("沒有結果可以繪圖。")
        return

    plt.figure(figsize=(10, 8))
    
    # 繪製現有設施
    plt.scatter(a, b, color='blue', marker='o', s=100, label='Existing Facilities ($E_j$)')
    for j, (ax, by) in enumerate(zip(a, b)):
        plt.annotate(f'$E_{j+1}$ ({ax},{by})', (ax, by), textcoords="offset points", xytext=(5,5), ha='left', fontsize=9)

    # 繪製新設施
    plt.scatter(x_new, y_new, color='red', marker='*', s=200, label='New Facilities ($N_i$)')
    for i, (nx, ny) in enumerate(zip(x_new, y_new)):
        plt.annotate(f'$N_{i+1}$ ({nx:.2f},{ny:.2f})', (nx, ny), textcoords="offset points", xytext=(-10,-20), ha='right', fontsize=9, color='red')
    
    # 圖形設定
    plt.xlabel('X-Coordinate')
    plt.ylabel('Y-Coordinate')
    plt.title('Optimal Multi-Facility Locations (Rectilinear Distance)')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    plt.axis('equal') # 確保 X 和 Y 軸比例一致
    plt.show()
    # 建議：將圖形存檔以供報告使用
    # plt.savefig("Facility_Location_Result.png")

if __name__ == "__main__":
    x_new, y_new, a, b = solve_facility_location()
    
    # 僅在成功取得最佳解時繪圖
    if x_new:
        plot_locations(x_new, y_new, a, b)