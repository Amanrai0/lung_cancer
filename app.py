import streamlit as st
import tensorflow as tf
import numpy as np
#Tensorflow model prediction
def model_prdiction(test_image):
    model = tf.keras.models.load_model('My_Lung_Cancer_new_dataset_Model.h5')
    image = tf.keras.preprocessing.image.load_img(test_image,target_size=(224,224))
    input_arr = tf.keras.preprocessing.image.img_to_array(image)
    input_arr = np.array([input_arr])
    prediction = model.predict(input_arr)
    result_index = np.argmax(prediction)
    class_labels = ['adenocarcinoma', 'benign', 'squamous_carcinoma']
    return class_labels[result_index]

#Sidebar
st.sidebar.title("DashBoard")
app_mode = st.sidebar.selectbox("Select Page",["Home","Disease Recognition"])

#Home page
if app_mode == "Home":
    st.header("Lung Cancer detection")
    image_path = "download.jpeg"
    st.image(image_path,use_column_width=True)

#Prediction Page
elif app_mode == "Disease Recognition":
    st.header("Disease Recognition")
    test_image = st.file_uploader("Choose an image")
    if st.button("Show Image"):
        st.image(test_image,use_column_width=True)
    #predict button
    if st.button("Predict"):
        with st.spinner("Please wait..."):
            st.write("Our Prediction")
            result_index = model_prdiction(test_image)
            st.success(f"Model is predicted that it is {result_index}")
