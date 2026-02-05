import streamlit as st
import base64
import json
import io
from PIL import Image
from openai import OpenAI
import os

OPENAI_API_KEY = st.secrets.get("API_KEY", "")
client = OpenAI(api_key=OPENAI_API_KEY)


# -------------------------
# Convert PIL image → base64
# -------------------------
def encode_image(image: Image.Image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")   # PIL image supports .save()
    return base64.b64encode(buffer.getvalue()).decode()


# -------------------------
# GPT-4o extraction
# -------------------------
def extract_label_data(base64_img):

    prompt = """
Extract clothing label information.

Return ONLY JSON:

{
  "size": "",
  "materials": [],
  "care_instructions": []
}
"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",   # cheaper & perfect for OCR
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{base64_img}"
                        },
                    },
                ],
            }
        ],
    )
    content = response.choices[0].message.content.strip()
    print("Raw GPT response:", content)  # Debugging line

    # remove markdown code fences if present
    if content.startswith("```"):
        content = content.split("```")[1]

    return json.loads(content)


# -------------------------
# Streamlit UI
# -------------------------
st.title("👕 Clothing Label Reader")

uploaded_file = st.file_uploader(
    "Upload label image",
    type=["png", "jpg", "jpeg", "webp"]
)

if uploaded_file:

    # ⭐ convert UploadedFile → PIL safely
    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded Label", use_container_width=True)

    if st.button("Extract Information"):

        with st.spinner("Reading label..."):

            base64_img = encode_image(image)  # ⭐ PASS PIL IMAGE (not uploaded_file)

            result = extract_label_data(base64_img)

        st.success("Done!")

        st.write("### 📏 Size")
        st.write(result["size"])

        st.write("### 🧵 Materials")
        for m in result["materials"]:
            st.write(f"• {m}")

        st.write("### 🧼 Care")
        for c in result["care_instructions"]:
            st.write(f"• {c}")
