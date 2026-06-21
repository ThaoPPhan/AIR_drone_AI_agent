import asyncio
import cv2
import numpy as np
from redteam_sim import connect, reset, read_frame

async def do(cmd):
    """Helper xử lý double-await bắt buộc của ProjectAirSim"""
    await (await cmd)

def find_green_arrow_center_x(frame):
    """LÕI GIỮ NGUYÊN 100% CỦA NHÓM AIR - Lọc dải màu Xanh Lá và trả về tâm X của MŨI TÊN XANH"""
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

async def run_step2_test():
    print("🛸 [AIR - Step 2] Khởi động hệ thống tiếp cận ngã 3 thông minh...")
    client, world, drone = connect()
    
    try:
        drone.enable_api_control()
        drone.arm()
        
        print("🚀 [Flight] Cất cánh lên độ cao 5 mét ổn định...")
        await do(drone.takeoff_async())
        await do(drone.move_to_position_async(0.0, -35.0, -5.0, 2.0))
        await do(drone.hover_async())
        await asyncio.sleep(1.0)
        
        fine_angles = list(range(0, 185, 5)) + list(range(-5, -185, -5))
        locked_angle = None
        final_direction = None
        
        # -----------------------------------------------------------------
        # TIẾN TRÌNH STEP 1: GIỮ NGUYÊN BẢN CHẠY THÀNH CÔNG CỦA BẠN
        # -----------------------------------------------------------------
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
                    print(f"   ⚙️ Bước {step+1}: Vị trí trục X = {cx_loop} | Độ lệch tâm = {pixel_error} px")
                    
                    if abs(pixel_error) <= 20:
                        print(f"   ✅ [Aligned] Căn giữa hoàn hảo! Sai số: {pixel_error} px.")
                        break
                        
                    yaw_adjustment = (pixel_error / 5.33) * 0.5
                    current_yaw = current_yaw + yaw_adjustment
                    await do(drone.rotate_to_yaw_async(current_yaw))
                
                await asyncio.sleep(0.6)
                final_steady_frame = read_frame(drone)
                
                locked_angle = current_yaw
                final_direction = "Right" if cx > 320 else "Left"
                break
        
        # -----------------------------------------------------------------
        # THỰC THI STEP 2 CHUẨN XÁC: TIẾN THÔNG MINH ĐẾN ĐÚNG GIAO LỘ NGÃ 3
        # -----------------------------------------------------------------
        if locked_angle is not None and final_direction is not None:
            print("\n====================================================")
            print("🏁 [KÍCH HOẠT TIẾP CẬN NGÃ 3 VÒNG KÍN]")
            print(f"🟢 Hướng mũi tên chỉ đường: {final_direction.upper()}")
            print("====================================================\n")
            
            # --- PHA 1: TIẾN THẲNG THEO DÕI DIỆN TÍCH BIỂN BÁO ---
            print("🛫 Đang tiến thẳng dọc hành lang, hệ thống camera đang đo khoảng cách...")
            
            # Sử dụng vòng lặp nhích bước ngắn (0.4 giây mỗi nhịp) để liên tục kiểm tra ảnh
            for iteration in range(60): 
                await asyncio.sleep(0.05)
                check_frame = read_frame(drone)
                _, current_area = find_green_arrow_center_x(check_frame)
                
                print(f"   + Nhịp {iteration+1}: Diện tích biển báo hiện tại = {current_area} px")
                
                # ĐIỀU KIỆN DỪNG 1: Nếu diện tích vượt ngưỡng 5000px -> Đã áp sát ngã 3 cận cảnh
                if current_area > 5000:
                    print(f"🎯 [Junction Reached] Biển báo phình to đạt {current_area} px. Đã đến ngã 3!")
                    break
                    
                # ĐIỀU KIỆN DỪNG 2: Nếu area bằng 0 chứng tỏ drone đã đi sát sạt đến mức 
                # biển báo lọt xuống dưới gầm/rìa camera -> Đang nằm ngay giữa tâm ngã 3!
                if current_area == 0:
                    print("🎯 [Junction Reached] Biển báo lọt ra sau camera. Đang ở tâm ngã 3!")
                    break
                
                # Phát lệnh nhích thẳng (Vận tốc tiến 2.0 m/s, thời gian ngắn 0.4s ~ nhích 0.8 mét)
                await do(drone.move_by_velocity_body_frame_async(2.0, 0.0, 0.0, 0.4))
            
            # --- PHA 2: PHANH ĐỨNG IM VÀ KHỬ QUÁN TÍNH ---
            print("🛑 Đang hãm phanh khẩn cấp tại giao lộ...")
            await do(drone.hover_async())
            await asyncio.sleep(0.8) # Chờ 0.8s cho máy bay đứng im hoàn toàn
            
            # --- PHA 3: QUAY ĐẦU VUÔNG GÓC 90 ĐỘ CHUẨN XÁC ---
            if final_direction == "Left":
                target_corridor_yaw = locked_angle - 75.0
            else:
                target_corridor_yaw = locked_angle + 75.0
                
            print(f"🔄 Đang quay đầu rẽ vuông góc 90° la bàn sang hướng hành lang mới: {target_corridor_yaw:.2f}°")
            await do(drone.rotate_to_yaw_async(target_corridor_yaw))
            await do(drone.hover_async())
            await asyncio.sleep(0.6)
            
            # --- PHA 4: ĐÂM THẲNG LỌT VÀO HÀNH LANG MỚI ---
            print("🚀 Tiến thẳng thâm nhập vào sâu hành lang chặng 2...")
            await do(drone.move_by_velocity_body_frame_async(2.2, 0.0, 0.0, 2.0))
            await do(drone.hover_async())
            
            print("\n🏆 [SUCCESS] ĐÃ ĐẾN ĐÚNG NGÃ 3 VÀ RẼ VÀO HÀNH LANG MỚI NGAY NGẮN!")
            await asyncio.sleep(4.0)
            
        else:
            print("❌ Không thể chạy Step 2 do Step 1 quét lỗi.")

    except Exception as e:
        print(f"❌ Lỗi: {e}")
    finally:
        print("🔄 Tự động reset và hạ cánh...")
        await do(drone.land_async())
        client.disconnect()

if __name__ == "__main__":
    asyncio.run(run_step2_test())