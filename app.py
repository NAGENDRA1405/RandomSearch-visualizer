import streamlit as st
from model_search import run_search
import matplotlib.pyplot as plt

st.title("🔎 Grid Search vs Random Search — Visualizer")

st.write("Click the button below to compare speed & accuracy.")

if st.button("Run Comparison"):
    res = run_search()

    st.subheader("⏱ Execution Time (seconds)")
    st.write("Grid Search:", round(res["grid_time"], 2))
    st.write("Random Search:", round(res["rand_time"], 2))

    st.subheader("🎯 Accuracy")
    st.write("Grid Search Accuracy:", res["grid_acc"])
    st.write("Random Search Accuracy:", res["rand_acc"])

    # -------- Visualization --------
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))

    # Time chart
    ax[0].bar(["Grid Search", "Random Search"], [res["grid_time"], res["rand_time"]])
    ax[0].set_title("Time Comparison")
    ax[0].set_ylabel("Seconds")

    # Accuracy chart
    ax[1].bar(["Grid Search", "Random Search"], [res["grid_acc"], res["rand_acc"]])
    ax[1].set_title("Accuracy Comparison")
    ax[1].set_ylabel("Accuracy")

    st.pyplot(fig)
