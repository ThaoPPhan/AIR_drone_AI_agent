import asyncio
import cv2
import numpy as np
from redteam_sim import connect, reset, read_frame

async def do(cmd):
    """Helper xử lý double-await bắt buộc của ProjectAirSim"""
    await (await cmd)

def get_fresh_frame(drone):
    """Xả sạch ảnh cũ trong bộ đệm GPU để lấy ảnh thời gian thực"""
    for _ in range(5):
        read_frame(drone)
    return read_frame(drone)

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
        
        # Đuôi mũi tên dày và nhiều pixel hơn đỉnh nhọn
        if left_pixels > right_pixels:
            return "Right"
        else:
            return "Left"
    return None

async def run_step1_test():
    print("🛸 [AIR - Step 1] Khởi động hệ thống Quét và Tối ưu hóa góc nhìn...")
    client, world, drone = connect()
    
    try:
        drone.enable_api_control()
        drone.arm()
        
        print("🚀 [Flight] Cất cánh lên độ cao 5 mét ổn định...")
        await do(drone.takeoff_async())
        await do(drone.move_to_position_async(0.0, -35.0, -5.0, 2.0))
        await do(drone.hover_async())
        await asyncio.sleep(1.0)
        
        # Mảng quét mịn la bàn 360 độ (mỗi nấc 5 độ)
        fine_angles = list(range(0, 185, 5)) + list(range(-5, -185, -5))
        
        # Mảng bộ nhớ lưu trữ các ứng viên nhìn thấy biển báo
        candidates = []
        
        print("🔄 [Radar Scan] Bắt đầu quét liên tục tìm góc nhìn đẹp nhất...")
        
        for angle in fine_angles:
            await do(drone.rotate_to_yaw_async(angle))
            await asyncio.sleep(0.25) # Tốc độ quét nhanh để tiết kiệm thời gian
            
            frame = get_fresh_frame(drone)
            cx, area = find_green_arrow_center_only(frame)
            
            if cx is not None:
                error = abs(cx - 320) # Tính độ lệch so với hồng tâm chính diện
                print(f"   📡 Thấy mục tiêu tại góc {angle}° | Trục X = {cx} (Lệch: {error} px)")
                candidates.append({
                    'angle': angle,
                    'error': error,
                    'frame': frame
                })
            elif len(candidates) > 0:
                # BẮT ĐƯỢC ĐIỂM DỪNG: Nếu đã từng thấy bảng và bây giờ ảnh về None 
                # chứng tỏ la bàn đã quét gạt qua hết tấm biển. Dừng quét ngay lập tức!
                print("   🛑 Đã quét bao phủ hết khu vực biển báo. Tiến hành phân tích dữ liệu...")
                break
                
        # --- BƯỚC TỐI ƯU HÓA TOÀN CỤC (GLOBAL OPTIMIZATION) ---
        if len(candidates) > 0:
            # Lọc ra ứng viên có sai số lệch tâm 'error' nhỏ nhất
            best_choice = min(candidates, key=lambda x: x['error'])
            best_angle = best_choice['angle']
            
            print(f"\n🎯 [Optimization Success] Tìm thấy góc nhìn thẳng đứng hoàn hảo nhất: {best_angle}°")
            print(f"    Sai số lệch tâm tối thiểu đo được: {best_choice['error']} px")
            
            # Ra lệnh xoay đúng 1 phát duy nhất về góc đỉnh cao này
            print("🔄 [Flight Action] Quay đầu dứt điểm về hướng chính diện...")
            await do(drone.rotate_to_yaw_async(best_angle))
            
            # BẮT BUỘC: Cho drone nghỉ hẳn 1.2 giây để đứng im phăng phắc, triệt tiêu mọi lực lắc khí động học
            print("⏳ Đang giữ trạng thái tĩnh ổn định camera...")
            await do(drone.hover_async())
            await asyncio.sleep(1.2)
            
            # Chụp bức ảnh tĩnh tuyệt đối để đọc hướng rẽ
            final_steady_frame = get_fresh_frame(drone)
            final_direction = bock_tach_huong_can_canh(final_steady_frame)
            
            if final_direction:
                print("\n====================================================")
                print(f"🏆 [STEP 1 SUCCESS] ĐÃ ĐỨNG ĐỐI DIỆN THẲNG ĐỨNG CHÍNH DIỆN 100%!")
                print(f"📍 Góc la bàn khóa hành lang: {best_angle:.2f}°")
                print(f"🟢 HƯỚNG MŨI TÊN GREEN CHỈ ĐƯỜNG: RẼ {final_direction.upper()}")
                print("====================================================\n")
                await asyncio.sleep(4.0)
            else:
                print("❌ Lỗi trích xuất hình dáng hình học mũi tên.")
        else:
            print("❌ [STEP 1 FAILED] Không tìm thấy màu XANH LÁ trên sa bàn.")

    except Exception as e:
        print(f"❌ Lỗi tiến trình: {e}")
    finally:
        print("🔄 Hạ cánh an toàn...")
        await do(drone.land_async())
        client.disconnect()

if __name__ == "__main__":
    asyncio.run(run_step1_test())