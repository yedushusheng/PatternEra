# 曲面校正脚本 - 瓷器曲面文字展平
# Surface Correction for Curved Porcelain Inscriptions

import cv2
import numpy as np
from typing import Tuple, List
import matplotlib.pyplot as plt


def detect_text_region(image: np.ndarray) -> np.ndarray:
    """
    检测文字区域
    使用图像处理技术定位瓷器上的文字区域
    
    Args:
        image: 输入图像 [H, W, C] 或 [H, W]
    
    Returns:
        mask: 文字区域掩码
    """
    # 转换为灰度图
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    
    # 高斯模糊去噪
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # 自适应阈值分割
    binary = cv2.adaptiveThreshold(
        blurred, 255, 
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 11, 2
    )
    
    # 形态学操作清理
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel)
    
    # 找到最大轮廓 (假设文字区域是最大的连通区域)
    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if len(contours) == 0:
        return np.ones_like(gray) * 255
    
    # 创建掩码
    mask = np.zeros_like(gray)
    max_contour = max(contours, key=cv2.contourArea)
    cv2.drawContours(mask, [max_contour], -1, 255, -1)
    
    return mask


def create_uniform_grid(mask: np.ndarray, 
                       num_grids: Tuple[int, int] = (19, 29)) -> np.ndarray:
    """
    创建均匀网格
    在文字区域上生成均匀分布的网格点
    
    论文中提到将标签区域分为551个子块 (19×29)
    
    Args:
        mask: 文字区域掩码
        num_grids: 网格数量 (高, 宽)
    
    Returns:
        grid_points: 网格点坐标 [num_grids[0]+1, num_grids[1]+1, 2]
    """
    h, w = mask.shape
    grid_h, grid_w = num_grids
    
    # 找到掩码的边界框
    y_indices, x_indices = np.where(mask > 0)
    if len(y_indices) == 0:
        # 如果没有检测到文字，使用整个图像
        y_min, y_max = 0, h
        x_min, x_max = 0, w
    else:
        y_min, y_max = y_indices.min(), y_indices.max()
        x_min, x_max = x_indices.min(), x_indices.max()
    
    # 生成均匀网格点
    y_points = np.linspace(y_min, y_max, grid_h + 1)
    x_points = np.linspace(x_min, x_max, grid_w + 1)
    
    grid_points = np.zeros((grid_h + 1, grid_w + 1, 2), dtype=np.float32)
    
    for i, y in enumerate(y_points):
        for j, x in enumerate(x_points):
            grid_points[i, j] = [x, y]
    
    return grid_points


def flatten_surface(image: np.ndarray,
                   mask: np.ndarray,
                   grid_points: np.ndarray,
                   output_size: Tuple[int, int] = (580, 380)) -> np.ndarray:
    """
    曲面展平
    使用透视变换将曲面文字展平为2D平面
    
    论文图4-5描述的流程:
    1. 将标签区域分为551个子块
    2. 每个子块进行透视变换
    3. 拼接所有变换后的子块
    
    Args:
        image: 原始图像
        mask: 文字区域掩码
        grid_points: 网格点坐标
        output_size: 输出图像尺寸 (宽, 高)
    
    Returns:
        flattened: 展平后的图像
    """
    h, w = image.shape[:2]
    grid_h, grid_w = grid_points.shape[0] - 1, grid_points.shape[1] - 1
    
    # 计算每个输出子块的大小
    block_w = output_size[0] // grid_w
    block_h = output_size[1] // grid_h
    
    # 创建输出图像
    if len(image.shape) == 3:
        flattened = np.zeros((grid_h * block_h, grid_w * block_w, 3), dtype=np.uint8)
    else:
        flattened = np.zeros((grid_h * block_h, grid_w * block_w), dtype=np.uint8)
    
    # 对每个网格块进行透视变换
    for i in range(grid_h):
        for j in range(grid_w):
            # 获取当前块的四个角点 (源图像)
            src_pts = np.array([
                grid_points[i, j],
                grid_points[i, j + 1],
                grid_points[i + 1, j + 1],
                grid_points[i + 1, j]
            ], dtype=np.float32)
            
            # 目标图像的四个角点 (规则矩形)
            dst_pts = np.array([
                [j * block_w, i * block_h],
                [(j + 1) * block_w, i * block_h],
                [(j + 1) * block_w, (i + 1) * block_h],
                [j * block_w, (i + 1) * block_h]
            ], dtype=np.float32)
            
            # 计算透视变换矩阵 (论文公式5)
            H = cv2.getPerspectiveTransform(src_pts, dst_pts)
            
            # 应用透视变换
            warped = cv2.warpPerspective(image, H, (block_w, block_h))
            
            # 放置到输出图像
            if len(image.shape) == 3:
                flattened[i*block_h:(i+1)*block_h, j*block_w:(j+1)*block_w] = warped
            else:
                flattened[i*block_h:(i+1)*block_h, j*block_w:(j+1)*block_w] = warped
    
    return flattened


def correct_curvature(image_path: str,
                     use_ml_segmentation: bool = False,
                     model_path: str = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    完整的曲面校正流程
    
    Args:
        image_path: 输入图像路径
        use_ml_segmentation: 是否使用EGE-UNet进行分割
        model_path: EGE-UNet模型路径
    
    Returns:
        original: 原始图像
        flattened: 展平后的图像
    """
    # 读取图像
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"无法读取图像: {image_path}")
    
    # 步骤1: 文字区域分割
    if use_ml_segmentation and model_path:
        # 使用EGE-UNet进行分割 (需要加载模型)
        # 这里简化处理，使用传统方法
        mask = detect_text_region(image)
    else:
        # 使用传统图像处理方法
        mask = detect_text_region(image)
    
    # 步骤2: 创建均匀网格
    grid_points = create_uniform_grid(mask, num_grids=(19, 29))
    
    # 步骤3: 曲面展平
    flattened = flatten_surface(image, mask, grid_points)
    
    return image, flattened


def visualize_correction_process(image: np.ndarray,
                                mask: np.ndarray,
                                grid_points: np.ndarray,
                                flattened: np.ndarray,
                                save_path: str = None):
    """
    可视化曲面校正过程
    复现论文图5的效果
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # 原始图像
    axes[0, 0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title('Original Image')
    axes[0, 0].axis('off')
    
    # 分割掩码
    axes[0, 1].imshow(mask, cmap='gray')
    axes[0, 1].set_title('Segmentation Mask')
    axes[0, 1].axis('off')
    
    # 带网格的图像
    grid_img = image.copy()
    grid_h, grid_w = grid_points.shape[0] - 1, grid_points.shape[1] - 1
    
    # 绘制网格线
    for i in range(grid_h + 1):
        for j in range(grid_w + 1):
            pt = tuple(grid_points[i, j].astype(int))
            cv2.circle(grid_img, pt, 3, (0, 255, 0), -1)
            
            if j < grid_w:
                pt_next = tuple(grid_points[i, j + 1].astype(int))
                cv2.line(grid_img, pt, pt_next, (0, 255, 0), 1)
            if i < grid_h:
                pt_down = tuple(grid_points[i + 1, j].astype(int))
                cv2.line(grid_img, pt, pt_down, (0, 255, 0), 1)
    
    axes[1, 0].imshow(cv2.cvtColor(grid_img, cv2.COLOR_BGR2RGB))
    axes[1, 0].set_title('Grid Points')
    axes[1, 0].axis('off')
    
    # 展平后的图像
    axes[1, 1].imshow(cv2.cvtColor(flattened, cv2.COLOR_BGR2RGB))
    axes[1, 1].set_title('Flattened Surface')
    axes[1, 1].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"校正过程可视化已保存: {save_path}")
    else:
        plt.show()
    
    plt.close()


def preprocess_character_image(image: np.ndarray,
                              target_size: Tuple[int, int] = (224, 224)) -> np.ndarray:
    """
    单字图像预处理
    复现论文图7的预处理流程
    
    预处理步骤:
    1. 灰度转换
    2. 尺寸缩放
    3. 灰度条填充
    4. 均值滤波降噪
    5. 归一化
    
    Args:
        image: 输入图像
        target_size: 目标尺寸
    
    Returns:
        processed: 预处理后的图像
    """
    # 1. 灰度转换
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    
    # 2. 尺寸缩放
    resized = cv2.resize(gray, target_size)
    
    # 3. 灰度条填充 (在边缘添加灰度条以保持比例)
    h, w = resized.shape
    if h != w:
        max_dim = max(h, w)
        padded = np.ones((max_dim, max_dim), dtype=np.uint8) * 128
        y_offset = (max_dim - h) // 2
        x_offset = (max_dim - w) // 2
        padded[y_offset:y_offset+h, x_offset:x_offset+w] = resized
        resized = cv2.resize(padded, target_size)
    
    # 4. 均值滤波降噪
    denoised = cv2.blur(resized, (3, 3))
    
    # 5. 归一化到 [0, 1]
    normalized = denoised.astype(np.float32) / 255.0
    
    return normalized


def extract_characters(flattened_image: np.ndarray,
                      min_char_size: Tuple[int, int] = (30, 30),
                      max_char_size: Tuple[int, int] = (150, 150)) -> List[np.ndarray]:
    """
    从展平图像中提取单字
    
    Args:
        flattened_image: 展平后的图像
        min_char_size: 最小字符尺寸
        max_char_size: 最大字符尺寸
    
    Returns:
        characters: 提取的单字图像列表
    """
    # 转换为灰度图
    if len(flattened_image.shape) == 3:
        gray = cv2.cvtColor(flattened_image, cv2.COLOR_BGR2GRAY)
    else:
        gray = flattened_image.copy()
    
    # 二值化
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    # 查找轮廓
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    characters = []
    
    for contour in contours:
        # 获取边界框
        x, y, w, h = cv2.boundingRect(contour)
        
        # 过滤不符合尺寸的字符
        if (min_char_size[0] <= w <= max_char_size[0] and
            min_char_size[1] <= h <= max_char_size[1]):
            
            # 提取字符区域
            char = gray[y:y+h, x:x+w]
            
            # 预处理
            char_processed = preprocess_character_image(char)
            
            characters.append(char_processed)
    
    # 按x坐标排序 (从左到右)
    characters_with_pos = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if (min_char_size[0] <= w <= max_char_size[0] and
            min_char_size[1] <= h <= max_char_size[1]):
            characters_with_pos.append((x, (y, y+h, x, x+w)))
    
    characters_with_pos.sort(key=lambda x: x[0])
    
    # 重新提取并按顺序排列
    sorted_characters = []
    for _, (y1, y2, x1, x2) in characters_with_pos:
        char = gray[y1:y2, x1:x2]
        char_processed = preprocess_character_image(char)
        sorted_characters.append(char_processed)
    
    return sorted_characters


# 使用示例
if __name__ == "__main__":
    print("曲面校正工具模块")
    print("\n主要功能:")
    print("  1. detect_text_region: 检测文字区域")
    print("  2. create_uniform_grid: 创建均匀网格")
    print("  3. flatten_surface: 曲面展平")
    print("  4. correct_curvature: 完整校正流程")
    print("  5. preprocess_character_image: 单字预处理")
    print("  6. extract_characters: 单字提取")
    
    print("\n使用示例:")
    print("  from surface_correction import correct_curvature")
    print("  original, flattened = correct_curvature('path/to/image.jpg')")
