"""
Visualization Utilities
可视化工具 - 显示分割结果、骨架等
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, Optional
import torch


class VeinVisualizer:
    """静脉分割结果可视化器"""
    
    @staticmethod
    def visualize_segmentation(
        original_image: np.ndarray,
        prob_map: np.ndarray,
        skeleton: Optional[np.ndarray] = None,
        save_path: Optional[str] = None,
        show: bool = True
    ) -> np.ndarray:
        """
        可视化分割结果
        
        Args:
            original_image: 原始图像 [H, W], 范围[0, 1]
            prob_map: 血管概率图 [H, W], 范围[0, 1]
            skeleton: 骨架图 [H, W], 0或1 (可选)
            save_path: 保存路径 (可选)
            show: 是否显示
        
        Returns:
            visualization: 可视化结果 [H, W, 3]
        """
        # 转换为uint8
        original_uint8 = (original_image * 255).astype(np.uint8)
        prob_uint8 = (prob_map * 255).astype(np.uint8)
        
        # 创建RGB图像
        h, w = original_image.shape
        
        # 方式1: 原始图像 + 红色血管叠加
        overlay_red = cv2.cvtColor(original_uint8, cv2.COLOR_GRAY2BGR)
        
        # 血管区域染成红色
        mask = prob_map > 0.5  # 阈值0.5
        overlay_red[mask, 2] = 255  # R通道
        overlay_red[mask, 0] = overlay_red[mask, 0] // 2  # 降低B通道
        overlay_red[mask, 1] = overlay_red[mask, 1] // 2  # 降低G通道
        
        # 方式2: 原始图像 + 绿色血管叠加
        overlay_green = cv2.cvtColor(original_uint8, cv2.COLOR_GRAY2BGR)
        overlay_green[mask, 1] = 255  # G通道
        overlay_green[mask, 0] = overlay_green[mask, 0] // 2
        overlay_green[mask, 2] = overlay_green[mask, 2] // 2
        
        # 方式3: 热力图
        heatmap = cv2.applyColorMap(prob_uint8, cv2.COLORMAP_JET)
        overlay_heatmap = cv2.addWeighted(
            cv2.cvtColor(original_uint8, cv2.COLOR_GRAY2BGR),
            0.6,
            heatmap,
            0.4,
            0
        )
        
        # 如果有骨架，在上面绘制
        if skeleton is not None:
            skeleton_mask = skeleton > 0.5
            
            # 在红色叠加图上画白色骨架
            overlay_red[skeleton_mask] = [255, 255, 255]
            
            # 在绿色叠加图上画白色骨架
            overlay_green[skeleton_mask] = [255, 255, 255]
            
            # 在热力图上画白色骨架
            overlay_heatmap[skeleton_mask] = [255, 255, 255]
        
        # 创建对比图
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        # 原始图像
        axes[0, 0].imshow(original_uint8, cmap='gray')
        axes[0, 0].set_title('Original Image')
        axes[0, 0].axis('off')
        
        # 概率图 (灰度)
        axes[0, 1].imshow(prob_uint8, cmap='gray')
        axes[0, 1].set_title('Probability Map\n(白色=血管)')
        axes[0, 1].axis('off')
        
        # 骨架图
        if skeleton is not None:
            axes[0, 2].imshow(skeleton, cmap='gray')
            axes[0, 2].set_title('Skeleton\n(白色=骨架)')
        else:
            axes[0, 2].imshow(np.zeros_like(original_uint8), cmap='gray')
            axes[0, 2].set_title('No Skeleton')
        axes[0, 2].axis('off')
        
        # 红色叠加
        axes[1, 0].imshow(cv2.cvtColor(overlay_red, cv2.COLOR_BGR2RGB))
        axes[1, 0].set_title('Overlay (Red Vessels)')
        axes[1, 0].axis('off')
        
        # 绿色叠加
        axes[1, 1].imshow(cv2.cvtColor(overlay_green, cv2.COLOR_BGR2RGB))
        axes[1, 1].set_title('Overlay (Green Vessels)')
        axes[1, 1].axis('off')
        
        # 热力图
        axes[1, 2].imshow(cv2.cvtColor(overlay_heatmap, cv2.COLOR_BGR2RGB))
        axes[1, 2].set_title('Heatmap Overlay')
        axes[1, 2].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Visualization saved to {save_path}")
        
        if show:
            plt.show()
        else:
            plt.close()
        
        # 返回红色叠加作为默认可视化
        return overlay_red
    
    @staticmethod
    def create_color_legend() -> np.ndarray:
        """
        创建颜色图例
        
        Returns:
            legend: 图例图像
        """
        legend = np.ones((300, 400, 3), dtype=np.uint8) * 255
        
        # 文字说明
        font = cv2.FONT_HERSHEY_SIMPLEX
        
        cv2.putText(legend, "Vessel Segmentation Colors:", (10, 30),
                   font, 0.6, (0, 0, 0), 2)
        
        # 概率图
        cv2.rectangle(legend, (10, 50), (50, 90), (255, 255, 255), -1)
        cv2.rectangle(legend, (10, 50), (50, 90), (0, 0, 0), 2)
        cv2.putText(legend, "Probability Map: White vessels", (60, 75),
                   font, 0.5, (0, 0, 0), 1)
        
        # 骨架图
        cv2.rectangle(legend, (10, 100), (50, 140), (255, 255, 255), -1)
        cv2.rectangle(legend, (10, 100), (50, 140), (0, 0, 0), 2)
        cv2.putText(legend, "Skeleton: White lines", (60, 125),
                   font, 0.5, (0, 0, 0), 1)
        
        # 红色叠加
        cv2.rectangle(legend, (10, 150), (50, 190), (0, 0, 255), -1)
        cv2.putText(legend, "Overlay: Red vessels", (60, 175),
                   font, 0.5, (0, 0, 0), 1)
        
        # 绿色叠加
        cv2.rectangle(legend, (10, 200), (50, 240), (0, 255, 0), -1)
        cv2.putText(legend, "Overlay: Green vessels", (60, 225),
                   font, 0.5, (0, 0, 0), 1)
        
        # 热力图说明
        cv2.putText(legend, "Heatmap: Jet colormap", (10, 275),
                   font, 0.5, (0, 0, 0), 1)
        
        return legend
    
    @staticmethod
    def save_comparison(
        original: np.ndarray,
        prob_map: np.ndarray,
        skeleton: np.ndarray,
        save_path: str
    ):
        """
        保存三合一对比图
        
        Args:
            original: 原始图像 [H, W]
            prob_map: 概率图 [H, W]
            skeleton: 骨架图 [H, W]
            save_path: 保存路径
        """
        # 转换为uint8
        original_uint8 = (original * 255).astype(np.uint8)
        prob_uint8 = (prob_map * 255).astype(np.uint8)
        skeleton_uint8 = (skeleton * 255).astype(np.uint8)
        
        # 水平拼接
        comparison = np.hstack([original_uint8, prob_uint8, skeleton_uint8])
        
        cv2.imwrite(save_path, comparison)
        print(f"Comparison saved to {save_path}")


def demo_visualization():
    """演示可视化功能"""
    print("Creating demo visualization...")
    
    # 创建模拟数据
    h, w = 512, 512
    
    # 模拟原始图像
    original = np.random.rand(h, w) * 0.3 + 0.3
    
    # 模拟血管概率图 (几条血管)
    prob_map = np.zeros((h, w))
    
    # 绘制几条模拟血管
    for _ in range(5):
        x1, y1 = np.random.randint(0, w), np.random.randint(0, h)
        x2, y2 = np.random.randint(0, w), np.random.randint(0, h)
        cv2.line(prob_map, (x1, y1), (x2, y2), 1.0, 15)
    
    # 高斯模糊模拟真实概率图
    prob_map = cv2.GaussianBlur(prob_map, (15, 15), 0)
    
    # 模拟骨架
    skeleton = (prob_map > 0.7).astype(np.float32)
    skeleton = cv2.morphologyEx(skeleton, cv2.MORPH_CLOSE, np.ones((3, 3)))
    
    # 可视化
    visualizer = VeinVisualizer()
    visualizer.visualize_segmentation(
        original,
        prob_map,
        skeleton,
        save_path='demo_visualization.png',
        show=False
    )
    
    # 创建图例
    legend = visualizer.create_color_legend()
    cv2.imwrite('color_legend.png', legend)
    
    print("✓ Demo visualization created!")
    print("  - demo_visualization.png")
    print("  - color_legend.png")


if __name__ == "__main__":
    demo_visualization()
