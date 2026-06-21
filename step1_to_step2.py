import asyncio
import cv2
import numpy as np
from redteam_sim import connect, read_frame

# HARD mode: chỉ dùng camera + estimated kinematics, không dùng world pose/ground-truth
HARD_MODE = True

async def do(cmd):
    """Helper xử lý double-await bắt buộc của ProjectAirSim"""
    await (await cmd)

def get_fresh_frame(drone):
    """Xả sạch ảnh cũ trong bộ đệm GPU để lấy ảnh thời gian thực"""
    for _ in range(5):
        read_frame(drone)
    return read_frame(drone)

# =================================================================
# 🟢 THỦ THUẬT THỊ GIÁC STEP 1: MŨI TÊN XANH LÁ
# =================================================================

def find_green_arrow_center_only(frame):
    """Chỉ tìm tọa độ tâm X và diện tích của khối màu xanh lá để làm mốc quét"""
    if frame is None: return None, 0
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower_green = np.array([30, 40, 40])
    upper_green = np.array([95, 255, 255])
    mask_green = cv2.inRange(hsv, lower_green, upper_green)
    
    contours, _ = cv2.findContours(mask_green, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest)
        if area > 35: 
            M = cv2.moments(largest)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                return cx, area
    return None, 0

def bock_tach_huong_can_canh(frame):
    """Thuật toán mật độ pixel: Chỉ chạy khi biển báo đã nằm chính diện tâm 320"""
    if frame is None: return None
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower_green = np.array([30, 40, 40])
    upper_green = np.array([95, 255, 255])
    mask_green = cv2.inRange(hsv, lower_green, upper_green)
    
    contours, _ = cv2.findContours(mask_green, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(largest)
        
        crop_arrow = mask_green[y:y+h, x:x+w]
        mid_x = w // 2
        left_half = crop_arrow[:, :mid_x]
        right_half = crop_arrow[:, mid_x:]
        
        left_pixels = cv2.countNonZero(left_half)
        right_pixels = cv2.countNonZero(right_half)
        
        if left_pixels > right_pixels:
            return "Right"
        else:
            return "Left"
    return None

# =================================================================
# 🔵 THỦ THUẬT THỊ GIÁC STEP 2: QUẢ CẦU XANH DƯƠNG (NEW)
# =================================================================

def find_blue_spheres_info(frame, side=None):
    """
    Phân tích cụm bóng xanh dương:
    Trả về: (Tổng diện tích cụm bóng để đo khoảng cách, Số lượng bóng đếm được, Đếm chi tiết)
    side: "Left" = chỉ quét bóng bên trái (x < width//2)
          "Right" = chỉ quét bóng bên phải (x > width//2)
          None = quét cả hai bên
    """
    if frame is None: return 0, 0, 0
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    height, width = frame.shape[:2]
    
    # Dải màu xanh dương (Blue) chuẩn trong không gian Sim Unreal
    lower_blue = np.array([100, 50, 50])
    upper_blue = np.array([140, 255, 255])
    mask_blue = cv2.inRange(hsv, lower_blue, upper_blue)
    
    # Giới hạn ROI chỉ quét vùng horizon (không quét trời)
    y_start = int(height * 0.42)
    y_end = int(height * 0.80)
    roi = hsv[y_start:y_end, :]
    lower_blue = np.array([100, 50, 50])
    upper_blue = np.array([140, 255, 255])
    mask_blue = cv2.inRange(roi, lower_blue, upper_blue)
    
    # Chỉ quét bóng ở hướng chỉ định
    if side == "Left":
        mask_blue[:, width // 2 :] = 0
    elif side == "Right":
        mask_blue[:, :width // 2] = 0

    # Nối những mảnh nhỏ của cùng một quả bằng phép đóng (giữ hình tròn nguyên vẹn)
    kernel = np.ones((5, 5), np.uint8)
    mask_blue = cv2.morphologyEx(mask_blue, cv2.MORPH_CLOSE, kernel)
    
    contours, _ = cv2.findContours(mask_blue, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Lọc bỏ nhiễu hạt nhỏ xa xôi (chỉ giữ contour có diện tích > 50)
    valid_contours = [c for c in contours if cv2.contourArea(c) > 50]
    
    if not valid_contours:
        return 0, 0, 0
        
    total_area = sum(cv2.contourArea(c) for c in valid_contours)
    # Tách cụm bằng gom nhóm tâm khối để tránh đếm trùng do contour bị tách/ghép
    centers = []
    for c in valid_contours:
        M = cv2.moments(c)
        if M.get("m00", 0) != 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            centers.append((cx, cy))

    clusters = []
    for cx, cy in centers:
        placed = False
        for cl in clusters:
            mx = sum(x for x, _ in cl) / len(cl)
            my = sum(y for _, y in cl) / len(cl)
            if ((cx - mx) ** 2 + (cy - my) ** 2) ** 0.5 < 50:
                cl.append((cx, cy))
                placed = True
                break
        if not placed:
            clusters.append([(cx, cy)])

    count = len(clusters)
    
    return total_area, count, count


async def scan_for_largest_object(drone, steps=24):
    """Quét 360° tìm hướng có đối tượng lớn nhất (dựa trên màu/saturation)."""
    best_angle = None
    best_area = 0
    for i in range(steps):
        angle = int(i * 360 / steps)
        await do(drone.rotate_to_yaw_async(angle))
        await asyncio.sleep(0.15)
        frame = get_fresh_frame(drone)
        if frame is None:
            continue
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        # chọn các vùng có saturation cao (vật thể có màu hơn nền xám)
        mask = cv2.inRange(hsv, np.array([0, 60, 30]), np.array([180, 255, 255]))
        kernel = np.ones((7, 7), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        largest = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest)
        if area > best_area:
            best_area = area
            best_angle = angle
    # quay về góc trước khi approach
    if best_angle is not None:
        await do(drone.rotate_to_yaw_async(best_angle))
        await asyncio.sleep(0.2)
    return best_angle, best_area


async def approach_target(drone, heading, target_vehicle, max_steps=40, target_z=-5.0):
    """Tiến đến hướng đã chọn cho tới khi phát hiện đủ lớn (gần) hoặc timeout.
    Nếu target là Ice-Cream Truck thì thực hiện hạ cánh khi gần.
    """
    print(f"🚩 [NAV] Approach {target_vehicle} tại heading {heading}°")
    await do(drone.rotate_to_yaw_async(heading))
    await asyncio.sleep(0.2)
    for step in range(max_steps):
        await move_forward_hold_altitude(drone, 1.2, 0.8, target_z)
        frame = get_fresh_frame(drone)
        if frame is None:
            continue
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array([0, 60, 30]), np.array([180, 255, 255]))
        kernel = np.ones((7, 7), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            largest = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(largest)
            print(f"   🚀 Approach step {step}: detected area={area}")
            # ngưỡng gần (tùy scene) — nếu lớn nghĩa là đã đến gần
            if area > 15000:
                print("   ✅ Đã tới gần mục tiêu.")
                if target_vehicle.lower().startswith("ice"):
                    print("   🧊 Ice-Cream Truck -> Hạ cánh bên cạnh mục tiêu.")
                    await do(drone.land_async())
                else:
                    print("   🟢 Tiến vào phương tiện mục tiêu để hoàn tất nhiệm vụ.")
                    await do(drone.move_by_velocity_body_frame_async(1.0, 0.0, 0.0, 1.2))
                return True
    print("   ⚠️ Không tiếp cận được mục tiêu trong giới hạn bước.")
    return False


def _extract_z_from_state(state):
    # Tries a few common shapes returned by ProjectAirSim kinematics
    try:
        # object with pose.translation.z
        if hasattr(state, "pose") and hasattr(state.pose, "translation"):
            t = state.pose.translation
            if hasattr(t, "z"): return t.z
            if isinstance(t, dict) and "z" in t: return t["z"]
    except Exception:
        pass
    try:
        # dict-like
        if isinstance(state, dict):
            if "translation" in state:
                tr = state["translation"]
                if isinstance(tr, dict) and "z" in tr: return tr["z"]
            if "pose" in state and isinstance(state["pose"], dict):
                tr = state["pose"].get("translation", {})
                if "z" in tr: return tr["z"]
    except Exception:
        pass
    return None


async def move_forward_hold_altitude(drone, vx, duration, target_z, kp=1.2, dt=0.2):
    """Di chuyển về phía trước với điều chỉnh giữ cao độ tham chiếu (NED z).
    duration: tổng thời gian (s). dt: bước điều khiển (s).
    """
    steps = max(1, int(duration / dt))
    for _ in range(steps):
        state = None
        try:
            state = drone.get_estimated_kinematics()
        except Exception:
            state = None
        current_z = _extract_z_from_state(state)
        if current_z is None:
            vz = 0.0
        else:
            error = target_z - current_z
            vz = kp * error
            vz = max(min(vz, 1.2), -1.2)
        await do(drone.move_by_velocity_body_frame_async(vx, 0.0, vz, dt))

# =================================================================
# 🛸 LUỒNG CHẠY LIÊN THÔNG STATE MACHINE
# =================================================================

async def run_mission_agent():
    print("🛸 [AIR] Bắt đầu khởi động bệ phóng tích hợp...")
    if HARD_MODE:
        print("🔒 [MODE] HARD mode active: chỉ dùng onboard vision + estimated kinematics.")
    client, world, drone = connect()
    
    best_angle = 0
    final_direction = None
    
    try:
        drone.enable_api_control()
        drone.arm()
        
        # ---------------------------------------------------------
        # CHẶNG 1: QUÉT LA BÀN & CHỐT HƯỚNG MŨI TÊN
        # ---------------------------------------------------------
        print("🚀 [Chặng 1] Cất cánh lên độ cao 5 mét ổn định...")
        await do(drone.takeoff_async())
        await do(drone.move_to_position_async(0.0, -35.0, -5.0, 2.0))
        await do(drone.hover_async())
        await asyncio.sleep(1.0)
        # Desired cruising altitude (NED z, negative up)
        desired_z = -5.0
        
        fine_angles = list(range(0, 185, 5)) + list(range(-5, -185, -5))
        candidates = []
        
        print("🔄 [Radar Scan] Bắt đầu quét tìm góc nhìn đẹp nhất...")
        for angle in fine_angles:
            await do(drone.rotate_to_yaw_async(angle))
            await asyncio.sleep(0.25)
            
            frame = get_fresh_frame(drone)
            cx, area = find_green_arrow_center_only(frame)
            
            if cx is not None:
                error = abs(cx - 320)
                candidates.append({'angle': angle, 'error': error})
            elif len(candidates) > 0:
                print("   🛑 Đã bao phủ hết khu vực biển báo. Dừng quét!")
                break
                
        if len(candidates) > 0:
            best_choice = min(candidates, key=lambda x: x['error'])
            best_angle = best_choice['angle']
            
            print(f"🎯 [Góc khóa chính diện]: {best_angle}°")
            await do(drone.rotate_to_yaw_async(best_angle))
            await do(drone.hover_async())
            await asyncio.sleep(1.2) # Chờ triệt tiêu quán tính rung lắc
            
            final_steady_frame = get_fresh_frame(drone)
            final_direction = bock_tach_huong_can_canh(final_steady_frame)
            print(f"🟢 [KẾT QUẢ STEP 1]: MŨI TÊN CHỈ HƯỚNG {final_direction.upper()}")
        else:
            print("❌ Thất bại chặng 1. Không tìm thấy mũi tên.")
            return

        # ---------------------------------------------------------
        # CHẶNG 2: RẼ VÀ TIẾP CẬN CẬN CẢNH BLUE SPHERES (NEW)
        # ---------------------------------------------------------
        print("\n🎬 [START STEP 2] Bắt đầu tiến trình bẻ lái và săn tìm mục tiêu Chặng 2...")
        
        # 1. Bay thẳng theo hướng mũi tên chỉ (không cần rẽ 90°, giữ nguyên hướng best_angle)
        print(f"🔄 [Flight Action] Bay thẳng theo hướng MŨI TÊN {final_direction.upper()} (góc {best_angle}°)")
        await do(drone.rotate_to_yaw_async(best_angle))
        await move_forward_hold_altitude(drone, 2.0, 4.0, desired_z)
        await asyncio.sleep(0.3)
        await do(drone.hover_async())

        if final_direction == "Left":
            new_yaw = best_angle - 5
            print(f"↩️ Quay trái 5°: {best_angle} -> {new_yaw}")
            await do(drone.rotate_to_yaw_async(new_yaw))
            await asyncio.sleep(0.4)
            await do(drone.hover_async())

        elif final_direction == "Right":
            new_yaw = best_angle + 5
            print(f"↪️ Quay phải 5°: {best_angle} -> {new_yaw}")
            await do(drone.rotate_to_yaw_async(new_yaw))
            await asyncio.sleep(0.4)
            await do(drone.hover_async())
        
        print("🚀 [Flight Action] Phóng dọc hành lang, kích hoạt radar dò tìm Blue Spheres...")
        spheres_reached = False
        # 2. Vòng lặp Tiến tịnh tiến theo Body Frame kết hợp đo khoảng cách thời gian thực
        for iteration in range(1, 50):
            # Di chuyển tịnh tiến tiến lên với vận tốc an toàn (1.5 m/s trong 0.4 giây mỗi nhịp)
            await move_forward_hold_altitude(drone, 1.5, 1.0, desired_z)
            
            # Đọc khung hình và tính toán độ lớn hình học của quả cầu
            # CHỈ quét bóng ở hướng chỉ định (Left hoặc Right)
            frame = get_fresh_frame(drone)
            total_area, rough_count, _ = find_blue_spheres_info(frame, side=final_direction)
            
            if total_area > 0:
                print(f"   📡 [Radar Info] Nhịp {iteration}: Diện tích cụm bóng = {total_area} px | Đếm sơ bộ = {rough_count}")
            
            # NGƯỠNG ÁP SÁT LÝ TƯỞNG: Khi tổng diện tích pixel màu xanh dương đạt >= 4500,
            # Chứng tỏ drone đã bay sát sạt trước mặt cụm bóng, đảm bảo độ nét tuyệt đối để đếm.
            if total_area >= 4500:
                print("🎯 [Target Locked] Đã áp sát cực gần cụm Blue Spheres ở khoảng cách an toàn!")
                spheres_reached = True
                break
                
        # 3. Phanh khẩn cấp, đứng im phăng phắc để chụp ảnh tĩnh đếm bóng chuẩn xác
        print("🛑 Hãm phanh. Đang giữ trạng thái tĩnh ổn định camera chống nhòe hình (Motion Blur)...")
        await do(drone.hover_async())
        await asyncio.sleep(1.5) 
        
        # 4. Chốt hạ số lượng bằng voting từ 10 frame liên tiếp để tránh nhiễu
        print("🗳️  [Voting] Lấy vote từ 10 frame để chốt số lượng chính xác...")
        vote_counts = []
        for _ in range(10):
            frame = get_fresh_frame(drone)
            _, _, cnt = find_blue_spheres_info(frame, side=final_direction)
            vote_counts.append(cnt)
            await asyncio.sleep(0.15)
        
        if vote_counts:
            final_sphere_count = max(set(vote_counts), key=vote_counts.count)
            print(f"   Vote scores: {vote_counts}")
            print(f"   Chốt theo vote: {final_sphere_count}")
        else:
            final_sphere_count = 0
        
        if final_sphere_count > 0:
            print("\n====================================================")
            print(f"🏆 [STEP 2 SUCCESS] ĐÃ ÁP SÁT VÀ PHÂN TÍCH THÀNH CÔNG!")
            print(f"🔵 SỐ LƯỢNG BLUE SPHERES ĐẾM ĐƯỢC: {final_sphere_count} QUẢ (CHỈNH CHỈ {final_direction.upper()})")
            
            turn2_direction = "Left" if final_sphere_count % 2 == 0 else "Right"
            print(f"📊 {final_sphere_count} là số {'CHẴN' if final_sphere_count % 2 == 0 else 'LẺ'} -> TURN 2: {turn2_direction.upper()}")
            
            path_tuple = (final_direction, turn2_direction)
            vehicle_map = {
                ("Left", "Left"): "Tank",
                ("Left", "Right"): "Boat",
                ("Right", "Left"): "Jet",
                ("Right", "Right"): "Ice-Cream Truck",
            }
            target_vehicle = vehicle_map.get(path_tuple, "Unknown")
            print(f"🎯 ROUTE: {final_direction.upper()} -> {turn2_direction.upper()} = {target_vehicle.upper()}")
            print("====================================================\n")
            # HARD mode: luôn quét 360° bằng vision để tìm và tiếp cận mục tiêu
            best_heading, best_area = await scan_for_largest_object(drone)
            if best_heading is not None:
                print(f"🔎 Phát hiện mục tiêu lớn nhất tại {best_heading}° (area={best_area}) — tiếp cận...")
                success = await approach_target(drone, best_heading, target_vehicle, target_z=desired_z)
                if success:
                    print("✅ Đã tiếp cận mục tiêu — chặng hoàn tất.")
                else:
                    print("⚠️ Tiếp cận mục tiêu không thành công.")
            else:
                print("⚠️ Không tìm thấy mục tiêu trong phòng bằng quét ảnh.")
            await asyncio.sleep(2.0)
        else:
            print("❌ [STEP 2 FAILED] Không thể đếm được số lượng bóng.")

    except Exception as e:
        print(f"❌ Lỗi tiến trình tự hành: {e}")
    finally:
        print("🔄 Hạ cánh an toàn kết thúc bài kiểm tra...")
        await do(drone.land_async())
        client.disconnect()

if __name__ == "__main__":
    asyncio.run(run_mission_agent())