import streamlit as st
from streamlit_image_comparison import image_comparison
import torch
import torch.nn as nn
import numpy as np
from PIL import Image
import cv2
import io
import os

# ==========================================
# 1. ĐỊNH NGHĨA KIẾN TRÚC MODEL (Giữ nguyên)
# ==========================================
class ResidualDenseBlock(nn.Module):
    def __init__(self, in_features=64, growth_channels=32):
        super(ResidualDenseBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_features, growth_channels, 3, 1, 1)
        self.conv2 = nn.Conv2d(in_features + growth_channels, growth_channels, 3, 1, 1)
        self.conv3 = nn.Conv2d(in_features + 2 * growth_channels, growth_channels, 3, 1, 1)
        self.conv4 = nn.Conv2d(in_features + 3 * growth_channels, growth_channels, 3, 1, 1)
        self.conv5 = nn.Conv2d(in_features + 4 * growth_channels, in_features, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x

class RRDB(nn.Module):
    def __init__(self, in_features=64, growth_channels=32):
        super(RRDB, self).__init__()
        self.rdb1 = ResidualDenseBlock(in_features, growth_channels)
        self.rdb2 = ResidualDenseBlock(in_features, growth_channels)
        self.rdb3 = ResidualDenseBlock(in_features, growth_channels)

    def forward(self, x):
        out = self.rdb1(x)
        out = self.rdb2(out)
        out = self.rdb3(out)
        return out * 0.2 + x

class Generator(nn.Module):
    def __init__(self, in_channels=3, out_channels=3, n_residual_blocks=16, growth_channels=32):
        super(Generator, self).__init__()
        self.conv_first = nn.Conv2d(in_channels, 64, 3, 1, 1)
        trunk = [RRDB(64, growth_channels) for _ in range(n_residual_blocks)]
        self.trunk = nn.Sequential(*trunk)
        self.conv_trunk = nn.Conv2d(64, 64, 3, 1, 1)
        self.upconv1 = nn.Conv2d(64, 256, 3, 1, 1)
        self.upconv2 = nn.Conv2d(64, 256, 3, 1, 1)
        self.pixel_shuffle = nn.PixelShuffle(2)
        self.conv_hr = nn.Sequential(nn.Conv2d(64, 64, 3, 1, 1), nn.LeakyReLU(0.2, inplace=True))
        self.conv_last = nn.Conv2d(64, out_channels, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        out_first = self.conv_first(x)
        trunk_out = self.trunk(out_first)
        trunk_out = self.conv_trunk(trunk_out)
        out = torch.add(out_first, trunk_out)
        out = self.lrelu(self.pixel_shuffle(self.upconv1(out)))
        out = self.lrelu(self.pixel_shuffle(self.upconv2(out)))
        out = self.conv_last(self.conv_hr(out))
        return nn.Tanh()(out)

# ==========================================
# 2. HÀM XỬ LÝ ẢNH (FAST MODE + GRAIN)
# ==========================================

@st.cache_resource
def load_model(model_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    generator = Generator(n_residual_blocks=16).to(device)
    try:
        checkpoint = torch.load(model_path, map_location=device)
        if 'generator' in checkpoint:
            generator.load_state_dict(checkpoint['generator'])
        else:
            generator.load_state_dict(checkpoint)
        generator.eval()
        return generator, device
    except Exception as e:
        return None, None

def add_film_grain(image, strength=0.03):
    """
    Thêm nhiễu hạt (Film Grain) để khử độ nhựa của ảnh AI.
    strength: 0.02 - 0.05 là mức đẹp nhất.
    """
    img_np = np.array(image)
    h, w, c = img_np.shape
    
    # Tạo lớp nhiễu Gaussian
    noise = np.random.normal(0, 1, (h, w, c))
    
    # Cộng nhiễu vào ảnh (noise * strength * 255)
    noisy_image = img_np + noise * strength * 255
    
    # Cắt giá trị về khoảng hợp lệ [0, 255]
    noisy_image = np.clip(noisy_image, 0, 255).astype(np.uint8)
    
    return Image.fromarray(noisy_image)

def enhance_image(image_file, generator, device):
    # 1. Reset con trỏ
    image_file.seek(0)
    
    # Đọc dữ liệu ảnh
    file_bytes = np.asarray(bytearray(image_file.read()), dtype=np.uint8)
    if file_bytes.size == 0: return None, None
    
    img_cv = cv2.imdecode(file_bytes, 1)
    if img_cv is None: return None, None
        
    img_rgb = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)
    
    # 2. BẢO VỆ VRAM
    h, w, _ = img_rgb.shape
    max_dimension = 1200 
    
    if max(h, w) > max_dimension:
        scale = max_dimension / max(h, w)
        new_w, new_h = int(w * scale), int(h * scale)
        img_rgb_input = cv2.resize(img_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
    else:
        img_rgb_input = img_rgb

    # 3. CHUẨN BỊ TENSOR
    import torchvision.transforms as transforms
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    img_tensor = transform(Image.fromarray(img_rgb_input)).unsqueeze(0).to(device)

    # 4. CHẠY MODEL
    with torch.no_grad():
        gen_hr = generator(img_tensor)
    
    # 5. HẬU XỬ LÝ CƠ BẢN
    gen_hr = gen_hr.squeeze(0).cpu().permute(1, 2, 0).numpy()
    gen_hr = (gen_hr + 1) / 2.0
    gen_hr = np.clip(gen_hr * 255, 0, 255).astype(np.uint8)
    
    return Image.fromarray(gen_hr), Image.fromarray(img_rgb_input)

# ==========================================
# 3. GIAO DIỆN WEB (UI)
# ==========================================

st.set_page_config(page_title="Khôi phục ảnh cũ", layout="centered", page_icon="images/icon-logo.png")

st.markdown("<h1 style='text-align: center;'>Phục Hồi Ảnh Cũ</h1>", unsafe_allow_html=True)

# Sidebar cấu hình
with st.sidebar:
    st.header("Load model")
    
    # Tự động phát hiện file model tốt nhất
    default_model = "saved_models/best_generator_final.pth"
    if os.path.exists("saved_models/best_generator_final.pth"):
        default_model = "saved_models/best_generator_final.pth"
        
    model_path = st.text_input("Đường dẫn Model (.pth)", default_model)

    # --- THANH ĐIỀU CHỈNH ĐỘ THẬT (FILM GRAIN) ---
    st.divider()
    st.markdown("### Hậu kỳ")
    grain_strength = st.slider(
        "Thêm nhiễu hạt (Film Grain)", 
        min_value=0.0, 
        max_value=0.1, 
        value=0.015,
        step=0.01,
        help="Tăng lên để ảnh trông thật hơn (bớt mịn). Mức đẹp nhất là 0.02 - 0.04"
    )
    # ---------------------------------------------
    
    # Load model
    generator, device = load_model(model_path)
    
    if generator:
        st.success(f"Đã load model")
        st.info(f"Đang chạy trên: **{torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}**")
    else:
        st.error("❌ Không tìm thấy file Model! Hãy kiểm tra đường dẫn.")

# Khu vực chính
uploaded_file = st.file_uploader("📂 Chọn ảnh để phục hồi...", type=["jpg", "png", "jpeg"])

if uploaded_file is not None and generator:
    image = Image.open(uploaded_file)
    st.image(image, caption="Ảnh gốc", width=400)
    
    if st.button("⚡ Bắt đầu Phục hồi", type="primary"):
        
        with st.spinner('Đang khôi phục & Đánh bóng ảnh...'):
            # 1. Chạy AI để làm nét
            restored_raw, original_img = enhance_image(uploaded_file, generator, device)
            
            if restored_raw:
                # 2. Áp dụng Film Grain (Đánh bóng)
                # Nếu slider > 0 thì thêm hạt, nếu = 0 thì giữ nguyên
                if grain_strength > 0:
                    final_img = add_film_grain(restored_raw, strength=grain_strength)
                else:
                    final_img = restored_raw

                # Resize ảnh gốc để so sánh
                target_size = final_img.size
                original_img_resized = original_img.resize(target_size, Image.BICUBIC)
                
                st.success("✨ Xử lý xong!")
                st.markdown("---")
                
                # --- SLIDER SO SÁNH ---
                image_comparison(
                    img1=original_img_resized,
                    img2=final_img,
                    label1="Ảnh Gốc",
                    label2="Ảnh Khôi phục",
                    width=700,
                    starting_position=50,
                    show_labels=True,
                    make_responsive=True,
                    in_memory=True
                )
                
                # Nút Download
                buf = io.BytesIO()
                final_img.save(buf, format="PNG")
                byte_im = buf.getvalue()
                
                st.download_button(
                    label="⬇️ Tải ảnh xuống",
                    data=byte_im,
                    file_name="restored_photo_polished.png",
                    mime="image/png",
                    use_container_width=True
                )
       
st.markdown("""
<hr>
<div style="text-align:center; font-size:14px; color:gray;">
<b>Trường Đại học Bình Dương</b><br>
Sinh viên thực hiện: <b>Nguyễn Quốc Duy Khang - 22050006</b><br>
Giảng viên hướng dẫn: <b>TS. Lê Hoàng Hiệp</b>
</div>
""", unsafe_allow_html=True)