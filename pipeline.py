

import os
import json
import numpy as np
import cv2
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Conv2D


MODEL_PATH = r"model\model.h5"
IMG_SIZE = (128, 128)  
model = tf.keras.models.load_model(MODEL_PATH)
print("✅ Model loaded from:", MODEL_PATH)

img_input_shape = model.inputs[0].shape
expected_channels = int(img_input_shape[-1]) if img_input_shape[-1] is not None else 1
clin_input_shape = model.inputs[1].shape
expected_clinical_dim = int(clin_input_shape[-1]) if clin_input_shape[-1] is not None else None
print(f"Model expects image channels = {expected_channels}, clinical dim = {expected_clinical_dim}")


def preprocess_for_model(path, img_size=IMG_SIZE):
  
    img_bgr = cv2.imread(path)
    if img_bgr is None:
        raise ValueError(f"Image not found: {path}")
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    img_gray = cv2.resize(img_gray, img_size)
    img_gray = img_gray.astype(np.float32)/255.0
    img_gray = np.expand_dims(img_gray, axis=-1)  # shape (H,W,1)
    return np.expand_dims(img_gray, axis=0), cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

def str2bool(ans):
    return str(ans).strip().lower() in ("yes", "y", "true", "1")


def ask_clinical_questions():
    answers = {}
    bullet_map = {True: "✅", False: "❌"}
    questions = [
        ("Do you have high blood pressure (BP)?", "bp"),
        ("Do you have diabetes?", "diabetes"),
        ("Do you smoke?", "smoke"),
        ("Any previous heart events?", "previous_cvd"),
        ("Any family history of cardiovascular disease?", "family_history"),
        ("Is your physical activity low?", "physical_activity_low"),
        ("Do you have a poor diet?", "poor_diet"),
        ("Do you consume alcohol?", "alcohol"),
        ("Is your stress level high?", "stress_high")
    ]
    for q, key in questions:
        while True:
            print(f"\n• {q} (Yes/No)")
            ans_raw = input("  > ").strip()
            if ans_raw.lower() in ("yes", "y", "true", "1"):
                answers[key] = True
                break
            elif ans_raw.lower() in ("no", "n", "false", "0"):
                answers[key] = False
                break
            else:
                print("  ❌ Invalid input, type Yes or No.")
        print(f"  {bullet_map[answers[key]]} Recorded")
    return answers, bullet_map


def compute_question_raw(ans_dict, bmi):
    major = 0.0
    if ans_dict.get("bp", False): major += 0.10
    if ans_dict.get("diabetes", False): major += 0.10
    if ans_dict.get("smoke", False): major += 0.08
    if ans_dict.get("previous_cvd", False): major += 0.08
    major = min(major, 0.28)
    minor = 0.0
    if bmi >= 18.5:
        minor += min((bmi - 18.5)/(40-18.5)*0.04, 0.04)
    if ans_dict.get("family_history", False): minor += 0.02
    if ans_dict.get("physical_activity_low", False): minor += 0.01
    if ans_dict.get("poor_diet", False): minor += 0.01
    if ans_dict.get("alcohol", False): minor += 0.01
    if ans_dict.get("stress_high", False): minor += 0.01
    minor = min(minor, 0.12)
    return major + minor


def find_last_conv_layer(model):
    for layer in reversed(model.layers):
        if isinstance(layer, Conv2D):
            return layer.name
    for layer in reversed(model.layers):
        if 'conv' in layer.name.lower():
            return layer.name
    raise RuntimeError("No Conv2D layer found in model.")

def gradcam_plus_plus_rgb(model, img_gray, img_rgb, clin_array, last_conv_name=None, alpha=0.5):
   
    if last_conv_name is None:
        last_conv_name = find_last_conv_layer(model)

    grad_model = Model(inputs=model.inputs,
                       outputs=[model.get_layer(last_conv_name).output, model.output])

    img_tensor = tf.convert_to_tensor(img_gray, dtype=tf.float32)
    clin_tensor = tf.convert_to_tensor(clin_array, dtype=tf.float32)

    with tf.GradientTape(persistent=True) as tape2:
        with tf.GradientTape() as tape1:
            conv_outputs, preds = grad_model([img_tensor, clin_tensor])
            if isinstance(preds, (list, tuple)):
                preds = preds[-1]
            if tf.rank(preds) == 0:
                preds = tf.reshape(preds, (1, 1))
            elif tf.rank(preds) == 1:
                preds = tf.expand_dims(preds, axis=0)
            pred_index = tf.math.argmax(preds[0])
            class_channel = preds[:, pred_index]

        grads = tape1.gradient(class_channel, conv_outputs)
    second_derivative = tape2.gradient(grads, conv_outputs)
    del tape2

    conv_outputs = conv_outputs[0]
    grads = grads[0]
    second_derivative = second_derivative[0]

    numerator = second_derivative
    denominator = 2.0 * second_derivative + tf.square(grads) + 1e-8
    alphas = tf.math.divide_no_nan(numerator, denominator)
    alphas = tf.nn.relu(alphas)
    weights = tf.reduce_sum(tf.maximum(grads, 0.0) * alphas, axis=(0, 1))
    heatmap = tf.reduce_sum(conv_outputs * weights, axis=-1)
    heatmap = tf.maximum(heatmap, 0.0)
    heatmap = heatmap / (tf.reduce_max(heatmap) + 1e-8)
    heatmap = heatmap.numpy()
    heatmap = cv2.resize(heatmap, (img_rgb.shape[1], img_rgb.shape[0]))

   
    heatmap_uint8 = np.uint8(255 * heatmap)
    heatmap_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(img_rgb.astype(np.uint8), 1-alpha, heatmap_rgb, alpha, 0)
    return overlay, heatmap_rgb


def main():
    print("🏥 RetiNova CLI\n")

    right_path = os.path.normpath(input("Enter path to RIGHT eye image (drag & drop works): ").strip().strip('"').strip("'"))
    left_path  = os.path.normpath(input("Enter path to LEFT eye image (drag & drop works): ").strip().strip('"').strip("'"))

    age = float(input("\nEnter age: "))
    sex = input("Enter sex (Male/Female): ").strip().lower()
    sex_val = 1 if sex=="male" else 0
    height_cm = float(input("Enter height (cm): "))
    weight_kg = float(input("Enter weight (kg): "))
    bmi = weight_kg / ((height_cm/100.0)**2)

    clinical_for_model = np.array([[age, sex_val]], dtype=np.float32)

    print("\nAnswer the following clinical questions:")
    answers, bullet_map = ask_clinical_questions()

   
    img_model_right, rgb_right = preprocess_for_model(right_path)
    img_model_left,  rgb_left  = preprocess_for_model(left_path)
    combined_for_model = np.mean([img_model_right, img_model_left], axis=0)

    
    pred = model.predict([combined_for_model, clinical_for_model])
    pred = np.array(pred).reshape(-1)
    model_pred = float(np.clip(pred[0],0,1))

   
    question_raw = compute_question_raw(answers, bmi)
    question_norm = float(np.clip(question_raw/0.40,0,1))

  
    combined = 0.6*model_pred + 0.4*question_norm

    print("\n🏥 Risk Results:")
    print(f"• Model Risk Score: {model_pred*100:.2f}%")
    print(f"• Question Risk Score: {question_norm*100:.2f}%")
    print(f"• Combined Risk Score: {combined*100:.2f}%")

    last_conv = find_last_conv_layer(model)
    overlay_r, heat_r = gradcam_plus_plus_rgb(model, img_model_right, rgb_right, clinical_for_model, last_conv)
    overlay_l, heat_l = gradcam_plus_plus_rgb(model, img_model_left,  rgb_left,  clinical_for_model, last_conv)

    base_dir = os.getcwd()
    overlay_r_path = os.path.join(base_dir, "right_gradcam.png")
    overlay_l_path = os.path.join(base_dir, "left_gradcam.png")
    cv2.imwrite(overlay_r_path, cv2.cvtColor(overlay_r, cv2.COLOR_RGB2BGR))
    cv2.imwrite(overlay_l_path, cv2.cvtColor(overlay_l, cv2.COLOR_RGB2BGR))


    report = {
        "input_right_eye": "file:///"+os.path.abspath(right_path).replace("\\","/"),
        "input_left_eye":  "file:///"+os.path.abspath(left_path).replace("\\","/"),
        "model_risk": float(model_pred),
        "question_risk": float(question_norm),
        "combined_risk": float(combined),
        "combined_label": "Normal" if combined<0.2 else "At Risk",
        "clinical_answers": {k: bullet_map[v] for k,v in answers.items()},
        "gradcam_right_path": "file:///"+os.path.abspath(overlay_r_path).replace("\\","/"),
        "gradcam_left_path":  "file:///"+os.path.abspath(overlay_l_path).replace("\\","/")
    }
    json_path = os.path.join(base_dir, "retinova_results.json")
    with open(json_path,"w") as f:
        json.dump(report, f, indent=2)

    print(f"\nGrad-CAM images saved as:\n {overlay_r_path}\n {overlay_l_path}")
    print(f"JSON report saved as:\n {json_path}")
    plt.figure(figsize=(10,5))
    plt.subplot(1,2,1)
    plt.imshow(overlay_r)
    plt.title("Right Eye Grad-CAM++ RGB")
    plt.axis("off")
    plt.subplot(1,2,2)
    plt.imshow(overlay_l)
    plt.title("Left Eye Grad-CAM++ RGB")
    plt.axis("off")
    plt.suptitle(f"Combined Risk: {combined*100:.2f}%", fontsize=14)
    plt.show()

if __name__=="__main__":
    main()
