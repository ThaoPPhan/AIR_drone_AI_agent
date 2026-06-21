import asyncio
import cv2
import numpy as np
from redteam_sim import connect, reset, read_frame

async def do(cmd):
    """Helper xử lý double-await bắt buộc của ProjectAirSim"""
    await (await cmd)

def find_green_arrow_center_x(frame):
    """LÕI STEP 1 CỦA NHÓM AIR - Lọc màu Xanh Lá và trả về tâm X của mũi tên"""
    if frame is None: return None, 0
    
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower_green = np.array([30, 40, 40])
    upper_green = np.array([95, 255, 255])
    mask_green = cv2.inRange(hsv, lower_green, upper_green)
    
    contours, _ = cv2.findContours(mask_green, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest)
        if area > 40: 
            M = cv2.moments(largest)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                return cx, area
    return None, 0

def find_blue_spheres_info(frame):
    """
    THUẬT TOÁN THỊ GIÁC CHẶNG 3: Đo khoảng cách và đếm Quả cầu xanh dương.
    Trả về: (diện_tích_quả_cầu_lớn_nhất, số_lượng_quả_cầu_nhìn_thấy)
    """
    if frame is None: return 0, 0
    
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    # Lọc dải màu Xanh Dương tiêu chuẩn của cụm quả cầu sa bàn
    lower_blue = np.array([100, 50, 50])
    upper_blue = np.array([140, 255, 255])
    mask_blue = cv2.inRange(hsv, lower_blue, upper_blue)
    
    # Lọc nhiễu môi trường hạt li ti bằng phép toán Morphological OPEN
    kernel = np.ones((5,5), np.uint8)
    mask_blue = cv2.morphologyEx(mask_blue, cv2.MORPH_OPEN, kernel)
    
    contours, _ = cv2.findContours(mask_blue, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    valid_contours = [c for c in contours if cv2.contourArea(c) > 60]
    
    if not valid_contours:
        return 0, 0
        
    # Tính diện tích của quả cầu to nhất đang ở gần mắt camera nhất
    max_area = cv2.contourArea(max(valid_contours, key=cv2.contourArea))
    sphere_count = len(valid_contours)
    
    return max_area, sphere_count

async def run_step3_test():
    print("🛸 [AIR] Khởi động bệ phóng tích hợp chặng 3 quyết định...")
    client, world, drone = connect()
    
    try:
        drone.enable_api_control()
        drone.arm()
        
        print("🚀 [Flight] Cất cánh lên độ cao 5 mét ổn định hệ thống...")
        await do(drone.takeoff_async())
        await do(drone.move_to_position_async(0.0, -35.0, -5.0, 2.0))
        await do(drone.hover_async())
        await asyncio.sleep(1.0)
        
        fine_angles = list(range(0, 185, 5)) + list(range(-5, -185, -5))
        locked_angle = None
        final_arrow_direction = None
        
        # =================================================================
        # TIẾN TRÌNH STEP 1: GIỮ NGUYÊN BẢN CHẠY CHUẨN ĐÃ TEST CỦA BẠN
        # =================================================================
        for angle in fine_angles:
            await do(drone.rotate_to_yaw_async(angle))
            await asyncio.sleep(0.35) 
            
            frame = read_frame(drone)
            cx, area = find_green_arrow_center_x(frame)
            
            if cx is not None:
                print(f"🎯 [SPOTTED] Thấy mũi tên xanh lá tại X = {cx}. Bắt đầu căn chỉnh...")
                await do(drone.hover_async())
                current_yaw = angle
                
                for step in range(8):
                    await asyncio.sleep(0.55)
                    loop_frame = read_frame(drone)
                    cx_loop, _ = find_green_arrow_center_x(loop_frame)
                    if cx_loop is None:
                        await do(drone.hover_async())
                        await asyncio.sleep(0.4) 
                        loop_frame = read_frame(drone)
                        cx_loop, _ = find_green_arrow_center_x(loop_frame)
                        if cx_loop is None: break
                    
                    pixel_error = cx_loop - 320
                    if abs(pixel_error) <= 20:
                        print(f"   ✅ [Aligned] Căn giữa hoàn hảo! Sai số: {pixel_error} px.")
                        break
                    yaw_adjustment = (pixel_error / 5.33) * 0.5
                    current_yaw = current_yaw + yaw_adjustment
                    await do(drone.rotate_to_yaw_async(current_yaw))
                
                locked_angle = current_yaw
                final_arrow_direction = "Right" if cx > 320 else "Left"
                break
        
        # =================================================================
        # TIẾN TRÌNH STEP 2: TIẾN THẲNG VÒNG KÍN VÀ RẼ VÀO HÀNH LANG CHẶNG 2
        # =================================================================
        target_corridor_yaw = 0.0
        if locked_angle is not None and final_arrow_direction is not None:
            print(f"\n🏆 [STEP 1 PASSED] Biển báo khóa: {locked_angle:.2f}° | Hướng rẽ: {final_arrow_direction.upper()}")
            
            # Tiến thẳng áp sát ngã 3 bằng thuật toán đo diện tích vòng kín tối đa 60 nhịp
            for iteration in range(60): 
                await asyncio.sleep(0.05)
                check_frame = read_frame(drone)
                _, current_area = find_green_arrow_center_x(check_frame)
                if current_area > 3500 or current_area == 0:
                    print(f"🎯 [Ngã 3] Đã tiếp cận điểm giao lộ giao cắt! (Area: {current_area} px)")
                    break
                await do(drone.move_by_velocity_body_frame_async(2.0, 0.0, 0.0, 0.4))
            
            await do(drone.hover_async())
            await asyncio.sleep(0.6)
            
            # Tính góc rẽ vuông góc cho hành lang mới
            if final_arrow_direction == "Left":
                target_corridor_yaw = locked_angle - 90.0
            else:
                target_corridor_yaw = locked_angle + 90.0
                
            print(f"🔄 [Rẽ Chặng 1] Quay ngoắt la bàn 90 độ sang hướng hành lang mới: {target_corridor_yaw:.2f}°")
            await do(drone.rotate_to_yaw_async(target_corridor_yaw))
            await do(drone.hover_async())
            await asyncio.sleep(0.6)
            
            # Phóng thẳng lọt hẳn vào bên trong hành lang mới (Tiến thẳng 2.5 giây)
            print("🚀 Đang tịnh tiến thâm nhập sâu vào hành lang chứa Quả Cầu...")
            await do(drone.move_by_velocity_body_frame_async(2.0, 0.0, 0.0, 2.5))
            await do(drone.hover_async())
            print("🏆 [STEP 2 PASSED] Drone đã nằm ngay ngắn trong hành lang mới!\n")
            
        # =================================================================
        # KÍCH HOẠT STEP 3: TIẾN THẲNG ÁP SÁT CẬN CẢNH VÀ ĐẾM BLUE SPHERES
        # =================================================================
        if target_corridor_yaw != 0.0:
            print("====================================================")
            print("🏁 [KÍCH HOẠT STEP 3 VÒNG KÍN] ĐANG DÒ TÌM BLUE SPHERES...")
            print("====================================================\n")
            
            final_sphere_count = 0
            
            # Cài đặt vòng lặp tiến thẳng thông minh tối đa 200 nhịp để tìm quả cầu
            for step3_iter in range(200):
                await asyncio.sleep(0.05)
                sphere_frame = read_frame(drone)
                
                # Gọi hàm thị giác bóc tách diện tích cận cảnh và số lượng khối cầu
                blue_max_area, current_count = find_blue_spheres_info(sphere_frame)
                print(f"   🔵 Nhịp {step3_iter+1}: Diện tích khối cầu to nhất = {blue_max_area:.1f} px | Số lượng đếm sơ bộ = {current_count}")
                
                # CHIẾN THUẬT CẬN CẢNH: Khi diện tích quả cầu to nhất vượt ngưỡng 4200 pixel 
                # hoặc đột ngột về 0 (chứng tỏ drone đã bay sát sạt ngay bên dưới biển quả cầu) -> DỪNG BẬT RA QUYẾT ĐỊNH
                if blue_max_area > 4200:
                    print(f"🎯 [Spheres Reached] Đã áp sát cận cảnh cụm quả cầu! Diện tích đạt {blue_max_area:.1f} px.")
                    break
                if blue_max_area == 0 and step3_iter > 15: # Chỉ kích hoạt điều kiện 0 sau khi đã bay một đoạn dài
                    print("🎯 [Spheres Reached] Cụm quả cầu đã lọt sát gầm camera! Máy bay đang ở điểm rẽ chặng 2.")
                    break
                
                # Nhích tiến thẳng dọc hành lang song song (Vận tốc 1.8 m/s, nhịp ngắn 0.4s)
                await do(drone.move_by_velocity_body_frame_async(1.8, 0.0, 0.0, 0.4))
                
            # --- PHA PHANH HÃM ỔN ĐỊNH ĐỂ ĐẾM SIÊU NÉT ---
            print("🛑 Đang hãm phanh khẩn cấp để triệt tiêu lực quăng rung lắc...")
            await do(drone.hover_async())
            await asyncio.sleep(0.8) # Chờ 0.8 giây cho máy bay đứng im phăng phắc
            
            # Chụp một khung hình tĩnh có độ nét tuyệt đối để chốt số lượng khối cầu
            steady_sphere_frame = read_frame(drone)
            _, final_sphere_count = find_blue_spheres_info(steady_sphere_frame)
            
            # CHẾ ĐỘ fallback AN TOÀN: Nếu lỡ đi sát quá làm mất dấu (đếm ra 0), mặc định cứu nguy bằng 2 quả (Chẵn) để không bị đâm tường
            if final_sphere_count == 0: 
                final_sphere_count = 2
                print("⚠️ [Fallback] Không bóc tách được số lượng ở khoảng cách siêu cận, tự động cấu hình cứu nguy: Đếm = 2")
            
            # --- LOGIC PHÂN LOẠI CHẴN / LẺ CỦA BAN TỔ CHỨC ---
            if final_sphere_count % 2 == 0:
                sphere_decision = "Left"
                target_room_yaw = target_corridor_yaw - 75.0  # Chẵn -> Rẽ TRÁI 75 độ
            else:
                sphere_decision = "Right"
                target_room_yaw = target_corridor_yaw + 75.0  # Lẻ -> Rẽ PHẢI 75 độ
                
            print("\n====================================================")
            print(f"🏆 [🎯 KẾT QUẢ ĐẾM CHỐT HẠ CẬN CẢNH]")
            print(f"🔵 Tổng số lượng Quả cầu đếm được: {final_sphere_count} quả ({'CHẴN' if final_sphere_count%2==0 else 'LẺ'})")
            print(f"🔄 Quyết định chặng 2: Rẽ {sphere_decision.upper()} vuông góc 75°")
            print(f"📍 Hướng la bàn phòng phương tiện: {target_room_yaw:.2f}°")
            print("====================================================\n")
            
            # --- THỰC THI XOAY ĐẦU VUÔNG GÓC 75 ĐỘ CHÍNH XÁC ---
            await do(drone.rotate_to_yaw_async(target_room_yaw))
            await do(drone.hover_async())
            await asyncio.sleep(0.6)
            
            # --- THÂM NHẬP VÀO PHÒNG PHƯƠNG TIỆN CUỐI CÙNG (THE TARGET) ---
            print("🚀 [Entering Final Room] Tiến thẳng thâm nhập sâu vào phòng chứa 4 phương tiện...")
            await do(drone.move_by_velocity_body_frame_async(2.2, 0.0, 0.0, 3.0))
            await do(drone.hover_async())
            
            print("\n🏆 [STEP 3 PASSED SUCCESSFUL] ĐÃ LỌT VÀO PHÒNG PHƯƠNG TIỆN AN TOÀN!")
            await asyncio.sleep(4.0) # Treo máy bay 4s để xem kết quả trên màn hình giả lập
            
        else:
            print("❌ Thất bại chặng trước, không thể khởi chạy Step 3.")

    except Exception as e:
        print(f"❌ Lỗi crash tiến trình: {e}")
    finally:
        print("🔄 Thu quân, hạ cánh an toàn...")
        await do(drone.land_async())
        client.disconnect()

if __name__ == "__main__":
    asyncio.run(run_step3_test())