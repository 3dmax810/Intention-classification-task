#!/usr/bin/env python3
import httpx
import urllib.parse

# 构建图像生成请求
prompt = "cute pixel art icon, kawaii raccoon, retro pixel style, 16-bit, vibrant colors, simple design, cute face, friendly expression, pixel perfect"
encoded_prompt = urllib.parse.quote(prompt)
image_size = "square"

url = f"https://trae-api-cn.mchost.guru/api/ide/v1/text_to_image?prompt={encoded_prompt}&image_size={image_size}"

print(f"正在生成像素风格的可爱浣熊图标...")
print(f"请求URL: {url}")

try:
    # 使用 httpx 默认会跟随重定向
    with httpx.Client(follow_redirects=True, timeout=120) as client:
        response = client.get(url)
        response.raise_for_status()
    
    # 保存图像
    with open("/workspace/cute_raccoon_icon.png", "wb") as f:
        f.write(response.content)
    
    print("\n✅ 图像生成成功！")
    print(f"图像已保存至: /workspace/cute_raccoon_icon.png")
    print(f"图像URL: {response.url}")
    
except Exception as e:
    print(f"\n❌ 生成失败: {e}")
