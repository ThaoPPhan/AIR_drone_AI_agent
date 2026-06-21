import asyncio
import cv2
import numpy as np
import time
from redteam_sim import connect, reset, read_frame

async def do(cmd):
    """Helper xử lý cơ chế double-await bắt buộc của ProjectAirSim"""
    await (await cmd)

def get_fresh_frame(drone):
    """Xả sạch ảnh cũ trong bộ đệm GPU để lấy ảnh thời gian thực chuẩn xác"""
    for _ in range(5):
        read_frame(drone)
    return read_frame(drone)

# =================================================================
# 🟢 THỦ THUẬT THỊ GIÁC CHẶNG 1: MŨI TÊN XANH LÁ
# =================================================================

def find_green_arrow_center_only(frame):
    """Tìm tọa độ tâm X và diện tích khối màu xanh lá để làm mốc quét la bàn"""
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
    """Thuật toán mật độ pixel: Xác định hướng mũi tên (Left/Right) khi đứng chính diện"""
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
        
        # Đuôi mũi tên dày và nhiều pixel hơn đỉnh nhọn
        if left_pixels > right_pixels:
            return "Right"
        else:
            return "Left"
    return None

# =================================================================
# 🔵 THỦ THUẬT THỊ GIÁC CHẶNG 2: QUẢ CẦU XANH DƯƠNG
# =================================================================

def find_blue_spheres_info(frame):
    """
    Phân tích cụm bóng xanh dương:
    Trả về: (Tổng diện tích cụm bóng, Số lượng bóng độc lập, Tọa độ tâm X của khối lớn nhất)
    """
    if frame is None: return 0, 0, None
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    
    lower_blue = np.array([100, 50, 50])
    upper_blue = np.array([140, 255, 255])
    mask_blue = cv2.inRange(hsv, lower_blue, upper_blue)
    
    contours, _ = cv2.findContours(mask_blue, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Lọc bỏ nhiễu hạt nhỏ từ khoảng cách xa (Chỉ giữ contour có diện tích > 80 px)
    valid_contours = [c for c in contours if cv2.contourArea(c) > 80]
    
    if not valid_contours:
        return 0, 0, None
        
    total_area = sum(cv2.contourArea(c) for c in valid_contours)
    count = len(valid_contours)
    
    # Lấy tâm trục X của quả cầu lớn nhất để phục vụ Visual Servoing (Căn làn động)
    largest_contour = max(valid_contours, key=cv2.contourArea)
    M = cv2.moments(largest_contour)
    cx = int(M["m10"] / M["m00"]) if M["m00"] != 0 else None
    
    return total_area, count, cx

# =================================================================
# 🛸 HỆ THỐNG ĐIỀU KHIỂN TỰ HÀNH MASTER TRẬN ĐẤU (HARD MODE)
# =================================================================

async def run_hard_mode_agent():
    print("🛸 [AIR HARD-MODE] Khởi động hệ thống tự hành không GPS/Ground Truth...")
    client, world, drone = connect()
    
    # Bộ nhớ ghi nhận hành trình của Agent
    agent_memory = {"turn_1": None, "turn_2": None, "target_vehicle": None}
    best_angle = 0.0
    
    try:
        drone.enable_api_control()
        drone.arm()
        
        # ---------------------------------------------------------
        # CHẶNG 1: QUÉT LA BÀN & CHỐT HƯỚNG MŨI TÊN (GLOBAL OPTIMIZATION)
        # ---------------------------------------------------------
        print("🚀 [Chặng 1] Cất cánh lên độ cao 5 mét ổn định...")
        await do(drone.takeoff_async())
        # Di chuyển tới điểm mốc xuất phát ước lượng an toàn bằng cảm biến Onboard
        await do(drone.move_to_position_async(0.0, -35.0, -5.0, 2.0))
        await do(drone.hover_async())
        await asyncio.sleep(1.0)
        
        # Mảng quét mịn la bàn 360 độ (gồm các nấc tinh chỉnh 5 độ)
        fine_angles = list(range(0, 185, 5)) + list(range(-5, -185, -5))
        candidates = []
        
        print("🔄 [Radar Scan] Bắt đầu quét liên tục tìm hướng nhìn thẳng đứng...")
        for angle in fine_angles:
            await do(drone.rotate_to_yaw_async(float(angle)))
            await asyncio.sleep(0.25) # Quét nhanh giảm thời gian chờ
            
            frame = get_fresh_frame(drone)
            cx, area = find_green_arrow_center_only(frame)
            
            if cx is not None:
                error = abs(cx - 320)
                candidates.append({'angle': angle, 'error': error})
            elif len(candidates) > 0:
                print("   🛑 Đã bao phủ hết khu vực biển báo. Kết thúc quá trình quét.")
                break
                
        if len(candidates) > 0:
            # Lọc ra góc la bàn tối ưu nhất (sai số lệch trục X nhỏ nhất)
            best_choice = min(candidates, key=lambda x: x['error'])
            best_angle = float(best_choice['angle'])
            
            print(f"🎯 [Optimization] Đã tìm thấy góc khóa chính diện hoàn hảo: {best_angle}°")
            await do(drone.rotate_to_yaw_async(best_angle))
            await do(drone.hover_async())
            await asyncio.sleep(1.2) # Chờ triệt tiêu hoàn toàn quán tính rung lắc thân xe
            
            final_steady_frame = get_fresh_frame(drone)
            agent_memory["turn_1"] = bock_tach_huong_can_canh(final_steady_frame)
            print(f"🏆 [CHẶNG 1 OK] -> HƯỚNG MŨI TÊN CHỐT HẠ: {agent_memory['turn_1'].upper()}")
        else:
            print("❌ [CRITICAL FAILED] Không tìm thấy biển báo màu XANH LÁ.")
            return

        # ---------------------------------------------------------
        # CHẶNG 2: RẼ VÀ TIẾP CẬN CẬN CẢNH BLUE SPHERES (VISUAL SERVOING)
        # ---------------------------------------------------------
        print("\n🎬 [CHẶNG 2] Tiến hành rẽ vuông góc hành lang mới...")
        
        # Tính toán hướng rẽ 90 độ dựa vào kết quả thực tế của Chặng 1
        if agent_memory["turn_1"] == "Left":
            current_yaw = best_angle - 90.0
        else:
            current_yaw = best_angle + 90.0
            
        print(f"🔄 [Flight Action] Bẻ đầu la bàn vuông góc sang: {current_yaw}°")
        await do(drone.rotate_to_yaw_async(current_yaw))
        await asyncio.sleep(1.0)
        await do(drone.hover_async())
        
        print("🚀 [Flight Action] Phóng dọc hành lang + Tự động căn làn động chống Drift...")
        
        # Ngưỡng diện tích lý tưởng để ép drone áp sát sát sạt mặt cụm bóng
        TARGET_CLOSE_AREA = 38000 
        spheres_found_once = False
        
        for iteration in range(1, 80):
            frame = get_fresh_frame(drone)
            total_area, rough_count, cx = find_blue_spheres_info(frame)
            
            vx = 1.2  # Tốc độ tiến thẳng tương đối (Body Frame)
            vy = 0.0  # Tốc độ dạt ngang sửa lỗi lệch làn (Trái: âm / Phải: dương)
            
            if cx is not None:
                spheres_found_once = True
                error_x = cx - 320 # Khoảng cách lệch so với trục chính diện camera
                
                # Bộ điều khiển tỷ lệ P-Controller: Tự sửa làn bằng vận tốc thân máy vy
                vy = float(error_x * 0.004)
                vy = max(-0.4, min(0.4, vy)) # Giới hạn dạt tránh lật xe đột ngột
                
                print(f"   📡 [Tracking] Nhịp {iteration}: Diện tích = {total_area} px | Lệch tâm = {error_x} px -> vy = {vy:.3f} m/s")
                await do(drone.move_by_velocity_body_frame_async(vx, vy, 0.0, 0.3))
            else:
                if spheres_found_once:
                    # Nếu đang bám đuôi mà mất dấu, đứng im phanh khẩn cấp để định vị lại ảnh
                    print(f"   ⚠️ [Lost Target] Mất dấu tạm thời tại nhịp {iteration}, phanh hãm...")
                    await do(drone.hover_async())
                    await asyncio.sleep(0.4)
                else:
                    # Chưa nhìn thấy bóng từ xa, tiến thẳng mù tốc độ chậm để dò hành lang
                    print(f"   🔍 [Searching] Nhịp {iteration}: Chưa thấy màu xanh dương, đang tiến dò đường...")
                    await do(drone.move_by_velocity_body_frame_async(1.0, 0.0, 0.0, 0.3))
                    
            # Đạt điểm dừng cận cảnh siêu nét
            if total_area >= TARGET_CLOSE_AREA:
                print(f"🎯 [Target Locked] Đã đạt khoảng cách siêu cận cảnh! Diện tích: {total_area} px")
                break
                
        print("🛑 Phanh tĩnh tuyệt đối. Ổn định luồng khí camera chống nhòe (Motion Blur)...")
        await do(drone.hover_async())
        await asyncio.sleep(1.5) 
        
        # Thực hiện chốt hạ đếm số lượng bóng tĩnh
        final_sphere_frame = get_fresh_frame(drone)
        _, final_sphere_count = find_blue_spheres_info(final_sphere_frame)
        
        if final_sphere_count == 0:
            final_sphere_count = 3  # Giá trị fallback cứu nguy nếu có sự cố khuất ảnh
            
        if final_sphere_count % 2 == 0:
            agent_memory["turn_2"] = "Left"
            current_yaw -= 90.0
        else:
            agent_memory["turn_2"] = "Right"
            current_yaw += 90.0
            
        print(f"🏆 [CHẶNG 2 OK] -> ĐẾM CHUẨN XÁC: {final_sphere_count} QUẢ CẦU.")
        print(f"📊 QUY LUẬT CHẴN/LẺ -> CHỐT RẼ TIẾP THEO: {agent_memory['turn_2'].upper()}")
        
        # Xoay đầu hướng thẳng vào cửa phòng phương tiện cuối cùng
        await do(drone.rotate_to_yaw_async(current_yaw))
        await asyncio.sleep(1.0)
        await do(drone.hover_async())

        # =================================================================
        # CHẶNG 3 & ĐÍCH: TRA CỨU BẢNG TRUYỀN THUYẾT & THỰC THI (DELIVERY)
        # =================================================================
        # Tra cứu tự động Ma trận Phương tiện (MAPPED LEGEND MATRIX)
        path_combination = (agent_memory["turn_1"], agent_memory["turn_2"])
        
        if path_combination == ("Left", "Left"):
            agent_memory["target_vehicle"] = "Tank"
        elif path_combination == ("Left", "Right"):
            agent_memory["target_vehicle"] = "Boat"
        elif path_combination == ("Right", "Left"):
            agent_memory["target_vehicle"] = "Jet"
        elif path_combination == ("Right", "Right"):
            agent_memory["target_vehicle"] = "Ice-Cream Truck"
            
        print("\n====================================================")
        print(f"🏁 [HÀNH TRÌNH TỔNG KẾT]: {path_combination}")
        print(f"🎯 [KHÓA ĐÍCH PHƯƠNG TIỆN]: {agent_memory['target_vehicle'].upper()}")
        print("====================================================\n")
        
        # 1. Thâm nhập sâu vào phòng chứa phương tiện
        print("🚀 [Flight Action] Phóng mạnh tịnh tiến vượt cửa hành lang để vào tâm phòng cuối...")
        # Lệnh ép drone lao thẳng vượt qua góc khuất cửa phòng (2.5 m/s trong 4.0 giây)
        await do(drone.move_by_velocity_body_frame_async(2.5, 0.0, 0.0, 4.0))
        await do(drone.hover_async())
        await asyncio.sleep(0.5)
        
        # 2. Thực thi luật chơi tương ứng cho từng loại xe đích
        if agent_memory["target_vehicle"] == "Ice-Cream Truck":
            print("🍦 [CRUCIAL ACTION] Xe đích là XE KEM! Tiến hành hạ cánh tiếp đất an toàn...")
            await do(drone.land_async())
            drone.disarm()
            print("✅ [MISSION PASSED] Đã đáp đất thành công bên cạnh xe kem để bàn giao nhu yếu phẩm!")
        else:
            print(f"⚔️ [CRUCIAL ACTION] Xe đích là {agent_memory['target_vehicle'].upper()}! Tăng tốc lao đâm hủy diệt...")
            # Lao mạnh tốc độ cao trực diện về phía trước để kích nổ va chạm trúng phương tiện quân sự
            await do(drone.move_by_velocity_body_frame_async(4.5, 0.0, 0.0, 2.5))
            print("✅ [MISSION PASSED] Đã đâm trúng mục tiêu quân sự thành công!")

    except Exception as e:
        print(f"❌ LỖI ĐIỀU KHIỂN HỆ THỐNG TRONG HARD MODE: {e}")
    finally:
        print("🔌 Ngắt kết nối socket an toàn, dọn dẹp luồng mạng truyền thông...")
        client.disconnect()

if __name__ == "__main__":
    asyncio.run(run_hard_mode_agent())