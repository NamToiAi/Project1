# Gọi các hàm thực thi (entry functions) từ các module bên trong thư mục src
from step1_mix_audio import generate_dataset
from step2_extract_mel import process_all_to_mel

def run_pipeline():
    """
    Hàm điều phối luồng dữ liệu (Data Pipeline).
    Thực thi tuần tự các bước tiền xử lý trực tiếp từ sóng âm sang phổ Mel.
    """
    print("="*50)
    print("BẮT ĐẦU XỬ LÝ DỮ LIỆU ÂM THANH (PIPELINE TỐI ƯU)")
    print("="*50)
    
    # Bước 1: Trộn tín hiệu tạo Ground Truth và dữ liệu nhiễu (Time-Stretch 30%)
    print("\n[1/2] ĐANG KHỞI TẠO TẬP DỮ LIỆU HỖN HỢP...")
    generate_dataset()
    
    # Bước 2: Truyền thẳng dữ liệu qua STFT và Mel-Filterbank để trích xuất đặc trưng
    print("\n[2/2] ĐANG TRÍCH XUẤT MA TRẬN MEL-SPECTROGRAM...")
    process_all_to_mel()
    
    print("\n" + "="*50)
    print("HOÀN TẤT! Dữ liệu đã sẵn sàng cho quá trình huấn luyện mạng Siamese.")
    print("="*50)

if __name__ == '__main__':
    run_pipeline()