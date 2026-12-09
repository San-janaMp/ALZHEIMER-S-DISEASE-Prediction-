import qrcode
from PIL import Image, ImageDraw, ImageFont

app_url = "https://YOUR-ACTUAL-APP-NAME.streamlit.app"
qr = qrcode.QRCode(version=2, error_correction=qrcode.constants.ERROR_CORRECT_H, box_size=14, border=2)
qr.add_data(app_url)
qr.make(fit=True)
qr_img = qr.make_image(fill_color="black", back_color="white").convert("RGB")

W, H = 1600, 950
card = Image.new("RGB", (W, H), "white")
draw = ImageDraw.Draw(card)

try:
    font = ImageFont.truetype("timesbd.ttf", 36)
except IOError:
    font = ImageFont.load_default()

line1 = "TEAM MEMBERS : DHANUSH L (1AM23CI031), SANJANA M P (1AM23CI130),"
line2 = "SMITHA K (1AM23CI146), VIKAS VATLALLI (1AM23CI179)"
caption = "QR CODE: Live Web Application & Project Dashboard"

def draw_centered_text(y, text):
    bbox = draw.textbbox((0, 0), text, font=font)
    text_w = bbox[2] - bbox[0]
    draw.text(((W - text_w) // 2, y), text, fill="black", font=font)

draw_centered_text(70, line1)
draw_centered_text(125, line2)

qr_x = (W - qr_img.width) // 2
qr_y = 240
card.paste(qr_img, (qr_x, qr_y))

draw_centered_text(qr_y + qr_img.height + 65, caption)

card.save("report_qr_card.png", dpi=(300, 300))
print("Saved report_qr_card.png successfully!")
