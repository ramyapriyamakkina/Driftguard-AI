import os
import re
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core.aws_client import (
    bootstrap_aws_resources,
    fetch_dynamodb_history,
    generate_bedrock_diagnosis,
    list_s3_objects,
    log_scan_to_dynamodb,
    upload_csv_to_s3,
)
from core.drift_engine import analyze_drift
from core.self_healer import heal_dataset

st.set_page_config(
    page_title="DriftGuard AI | 3D Winter ML Reliability & Self-Healing",
    page_icon="❄️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Session state for 3-stage navigation: landing -> auth -> dashboard
if "page_stage" not in st.session_state:
    st.session_state.page_stage = "landing"
if "user_profile" not in st.session_state:
    st.session_state.user_profile = None
if "healed_df" not in st.session_state:
    st.session_state.healed_df = None
if "heal_actions" not in st.session_state:
    st.session_state.heal_actions = []

# Global Midnight-Aurora 3D Grid Backdrop & Animations
st.markdown(
    """
    <style>
    #MainMenu {visibility: hidden;}
    /* Hide browser's duplicate password reveal icon so only Streamlit's clean eye shows */
    input::-ms-reveal,
    input::-ms-clear,
    input::-webkit-credentials-auto-fill-button {
        display: none !important;
    }
    footer {visibility: hidden;}
    .stApp {
        background-color: #040711;
        background-image:
            radial-gradient(circle at 18% 12%, rgba(56, 189, 248, 0.16) 0%, transparent 42%),
            radial-gradient(circle at 82% 28%, rgba(99, 102, 241, 0.16) 0%, transparent 45%),
            radial-gradient(circle at 50% 88%, rgba(14, 165, 233, 0.12) 0%, transparent 50%),
            linear-gradient(rgba(56, 189, 248, 0.04) 1px, transparent 1px),
            linear-gradient(90deg, rgba(56, 189, 248, 0.04) 1px, transparent 1px);
        background-size: 100% 100%, 100% 100%, 100% 100%, 44px 44px, 44px 44px;
        background-attachment: fixed;
        color: #F8FAFC;
    }
    @keyframes spin3d {
        0% { transform: rotateX(-20deg) rotateY(0deg); }
        100% { transform: rotateX(-20deg) rotateY(360deg); }
    }
    @keyframes floatCard3d {
        0%, 100% { transform: perspective(800px) rotateY(-8deg) rotateX(4deg) translateY(0px); }
        50% { transform: perspective(800px) rotateY(8deg) rotateX(-4deg) translateY(-10px); }
    }
    @keyframes pulseGlow {
        0%, 100% { box-shadow: 0 0 28px rgba(56, 189, 248, 0.28); }
        50% { box-shadow: 0 0 55px rgba(56, 189, 248, 0.6); }
    }
    .landing-3d-stage {
        position: relative;
        background: radial-gradient(circle at 50% 45%, #172554 0%, #090E1C 62%, #040711 100%);
        border: 1px solid rgba(56, 189, 248, 0.45);
        border-radius: 24px;
        padding: 48px 32px 42px 32px;
        text-align: center;
        overflow: hidden;
        animation: pulseGlow 4s infinite ease-in-out;
        margin-top: 10px;
        margin-bottom: 18px;
    }
    .bg-3d-cards {
        display: flex;
        justify-content: space-around;
        flex-wrap: wrap;
        gap: 16px;
        margin-bottom: 28px;
        opacity: 0.85;
    }
    .bg-holo-tile {
        background: rgba(15, 23, 42, 0.72);
        border: 1px solid rgba(56, 189, 248, 0.35);
        border-bottom: 3px solid #38BDF8;
        border-radius: 14px;
        padding: 12px 18px;
        font-size: 0.82rem;
        color: #BAE6FD;
        box-shadow: 0 12px 26px rgba(0, 0, 0, 0.55);
        animation: floatCard3d 5s infinite ease-in-out;
    }
    .scene-3d {
        width: 96px;
        height: 96px;
        perspective: 550px;
        flex-shrink: 0;
    }
    .center-cube-wrap {
        width: 96px;
        height: 96px;
        perspective: 550px;
        margin: 0 auto 22px auto;
    }
    .cube-3d {
        width: 100%;
        height: 100%;
        position: relative;
        transform-style: preserve-3d;
        animation: spin3d 9s infinite linear;
    }
    .face {
        position: absolute;
        width: 96px;
        height: 96px;
        border: 2px solid #38BDF8;
        background: rgba(56, 189, 248, 0.16);
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: 800;
        font-size: 13px;
        color: #F0F9FF;
        box-shadow: inset 0 0 20px rgba(56, 189, 248, 0.4);
    }
    .front  { transform: rotateY(0deg) translateZ(48px); }
    .back   { transform: rotateY(180deg) translateZ(48px); }
    .right  { transform: rotateY(90deg) translateZ(48px); }
    .left   { transform: rotateY(-90deg) translateZ(48px); }
    .top    { transform: rotateX(90deg) translateZ(48px); }
    .bottom { transform: rotateX(-90deg) translateZ(48px); }

    .auth-3d-box {
        background: linear-gradient(145deg, #0F172A 0%, #1E293B 100%);
        border: 1px solid rgba(56, 189, 248, 0.45);
        border-bottom: 4px solid #38BDF8;
        border-radius: 20px;
        padding: 28px 32px;
        box-shadow: 0 20px 45px rgba(0, 0, 0, 0.65), 0 0 30px rgba(56, 189, 248, 0.18);
        margin-top: 16px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# Detect OAuth redirect return from Google or GitHub account picker
qp = st.query_params
if "oauth_provider" in qp and st.session_state.page_stage != "dashboard":
    provider = qp["oauth_provider"]
    st.session_state.user_profile = {
        "name": f"{provider} Verified User",
        "provider": f"{provider} Account",
    }
    st.session_state.page_stage = "dashboard"
    st.query_params.clear()
    st.rerun()

# ==============================================================================
# STAGE 1: 3D HOLOGRAPHIC LANDING HERO PAGE
# ==============================================================================
if st.session_state.page_stage == "landing":
    st.markdown(
        """
        <style>
        [data-testid="stSidebar"] {display: none;}
        .landing-3d-stage {
            background: radial-gradient(circle at 50% 45%, #172554 0%, #090E1C 65%, #040711 100%);
            border: 1px solid rgba(56, 189, 248, 0.45);
            border-radius: 22px;
            padding: 40px 28px 36px 28px;
            text-align: center;
            box-shadow: 0 0 32px rgba(56, 189, 248, 0.22);
            margin-top: 6px;
            margin-bottom: 18px;
        }
        .bg-3d-cards {
            display: flex;
            justify-content: space-around;
            flex-wrap: wrap;
            gap: 14px;
            margin-bottom: 24px;
        }
        .bg-holo-tile {
            background: rgba(15, 23, 42, 0.85);
            border: 1px solid rgba(56, 189, 248, 0.35);
            border-bottom: 3px solid #38BDF8;
            border-radius: 12px;
            padding: 10px 16px;
            font-size: 0.82rem;
            color: #BAE6FD;
            transform: perspective(700px) rotateX(6deg);
        }
        </style>
        <div class="landing-3d-stage">
            <div class="bg-3d-cards">
                <div class="bg-holo-tile">📊 <strong>3D KS-Test Drift Engine</strong><br>Real-time Distribution Shift</div>
                <div class="bg-holo-tile">🧠 <strong>Amazon Bedrock GenAI</strong><br>Root-Cause Diagnosis</div>
                <div class="bg-holo-tile">🩹 <strong>Autonomous Self-Healing</strong><br>1-Click Outlier Rescale &amp; S3 Sync</div>
            </div>
            <div class="scene-3d" style="margin: 0 auto 20px auto;">
                <div class="cube-3d">
                    <div class="face front">AWS S3</div>
                    <div class="face back">3D DRIFT</div>
                    <div class="face right">BEDROCK</div>
                    <div class="face left">LAMBDA</div>
                    <div class="face top">DYNAMO</div>
                    <div class="face bottom">HEAL AI</div>
                </div>
            </div>
            <div style="display:inline-block; padding:4px 16px; border-radius:999px; background:rgba(56,189,248,0.16); border:1px solid #38BDF8; color:#38BDF8; font-size:0.78rem; font-weight:700; letter-spacing:0.12em; margin-bottom:10px;">
                ❄️ AWS WINTER HACKS • BHARAT BUILDS TOUR
            </div>
            <h1 style="margin:0; font-size:3rem; font-weight:900; background:linear-gradient(90deg, #FFFFFF, #38BDF8, #818CF8); -webkit-background-clip:text; -webkit-text-fill-color:transparent;">
                DriftGuard AI
            </h1>
            <p style="margin:10px auto 0 auto; max-width:650px; color:#CBD5E1; font-size:1.05rem; line-height:1.55;">
                3D Autonomous ML Data-Drift Detection, GenAI Root-Cause Diagnosis &amp; Self-Healing Cloud Platform for Winter Logistics Pipelines.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    _, mid_btn_col, _ = st.columns([1.2, 1, 1.2])
    with mid_btn_col:
        if st.button("🚀 Get Started", type="primary", use_container_width=True):
            st.session_state.page_stage = "auth"
            st.rerun()
    st.stop()


# ==============================================================================
# STAGE 2: SIGN IN / SIGN UP PAGE (GOOGLE, GITHUB & EMAIL)
# ==============================================================================
if "auth_subpage" not in st.session_state:
    st.session_state.auth_subpage = "login"
if "reset_target_email" not in st.session_state:
    st.session_state.reset_target_email = ""
if "generated_otp" not in st.session_state:
    st.session_state.generated_otp = "482910"
if "registered_users" not in st.session_state:
    st.session_state.registered_users = {
        "ramya@driftguard.ai": {"name": "Ramya Priya", "password": "Password@123"},
    }

if st.session_state.page_stage == "auth":
    st.markdown(
        "<style>[data-testid='stSidebar'] {display: none;}</style>", unsafe_allow_html=True)

    _, auth_col, _ = st.columns([1.05, 1.25, 1.05])
    with auth_col:
        # ----------------------------------------------------------------------
        # SUB-VIEW 1: WELCOME! (GOOGLE/GITHUB PICKER + VALIDATED EMAIL LOGIN)
        # ----------------------------------------------------------------------
        if st.session_state.auth_subpage == "login":
            st.markdown(
                "<h2 style='margin:6px 0 14px 0; color:#F8FAFC; font-weight:800;'>Welcome!</h2>", unsafe_allow_html=True)

            st.markdown(
                """
                <style>
                .st-key-open_google_picker button {
                    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='18' height='18' viewBox='0 0 24 24'%3E%3Cpath fill='%23EA4335' d='M12 5c1.6 0 3 .6 4.1 1.6l3.1-3.1C17.3 1.7 14.8 1 12 1 7.4 1 3.5 3.6 1.6 7.4l3.7 2.8C6.2 7.2 8.9 5 12 5z'/%3E%3Cpath fill='%234285F4' d='M23.5 12.3c0-.8-.1-1.6-.2-2.3H12v4.5h6.5c-.3 1.5-1.1 2.8-2.4 3.6l3.7 2.9c2.2-2 3.7-5 3.7-8.7z'/%3E%3Cpath fill='%23FBBC05' d='M5.3 14.8c-.2-.8-.4-1.6-.4-2.5s.2-1.7.4-2.5L1.6 7C.6 9 0 11.2 0 13.5s.6 4.5 1.6 6.5l3.7-2.8z'/%3E%3Cpath fill='%2334A853' d='M12 24c3.2 0 6-1.1 8-3l-3.7-2.9c-1.1.7-2.5 1.2-4.3 1.2-3.1 0-5.8-2.1-6.7-5l-3.7 2.8C3.5 21.4 7.4 24 12 24z'/%3E%3C/svg%3E") !important;
                    background-repeat: no-repeat !important;
                    background-position: 22px center !important;
                    padding-left: 34px !important;
                }
                .st-key-open_github_picker button {
                    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='18' height='18' viewBox='0 0 24 24' fill='%23F8FAFC'%3E%3Cpath d='M12 .3a12 12 0 0 0-3.8 23.4c.6.1.8-.3.8-.6v-2c-3.3.7-4-1.6-4-1.6-.6-1.4-1.4-1.8-1.4-1.8-1-.7.1-.7.1-.7 1.2.1 1.8 1.2 1.8 1.2 1 1.8 2.8 1.3 3.5 1 .1-.8.4-1.3.8-1.6-2.7-.3-5.5-1.3-5.5-6 0-1.2.5-2.3 1.3-3.1-.2-.4-.6-1.6.1-3.2 0 0 1-.3 3.3 1.2a11.5 11.5 0 0 1 6 0c2.3-1.5 3.3-1.2 3.3-1.2.7 1.6.3 2.8.1 3.2.8.8 1.3 1.9 1.3 3.2 0 4.6-2.8 5.6-5.5 5.9.4.4.8 1.1.8 2.2v3.3c0 .3.2.7.8.6A12 12 0 0 0 12 .3z'/%3E%3C/svg%3E") !important;
                    background-repeat: no-repeat !important;
                    background-position: 22px center !important;
                    padding-left: 34px !important;
                }
                </style>
                """,
                unsafe_allow_html=True,
            )

            g_col, gh_col = st.columns(2)
            with g_col:
                if st.button("Continue with Google", key="open_google_picker", use_container_width=True):
                    st.session_state.auth_subpage = "google_picker"
                    st.rerun()
            with gh_col:
                if st.button("Continue with GitHub", key="open_github_picker", use_container_width=True):
                    st.session_state.auth_subpage = "github_picker"
                    st.rerun()

            st.markdown(
                "<div style='text-align:center; color:#64748B; font-size:0.78rem; margin:12px 0;'>— OR CONTINUE WITH EMAIL —</div>",
                unsafe_allow_html=True,
            )

            tab_signin, tab_signup = st.tabs(["🔐 Log In", "✨ Sign Up"])
            with tab_signin:
                email_in = st.text_input(
                    "E-mail", placeholder="Enter registered e-mail", label_visibility="collapsed", key="signin_email")
                pass_in = st.text_input(
                    "Password", type="password", placeholder="Enter password", label_visibility="collapsed", key="signin_pass")

                rem_col, fp_col = st.columns([1.1, 1])
                with rem_col:
                    st.checkbox("Remember me", value=True,
                                key="remember_me_chk")
                with fp_col:
                    if st.button("Forgot password?", key="go_forgot_btn", use_container_width=True):
                        st.session_state.auth_subpage = "forgot"
                        st.rerun()

                if st.button("Log in", type="primary", use_container_width=True):
                    clean_email = email_in.strip().lower()
                    if not clean_email or not pass_in.strip():
                        st.error("Please enter both your email and password.")
                    elif clean_email not in st.session_state.registered_users:
                        st.error(
                            "⚠️ Email does not exist. Please switch to the **Sign Up** tab to create an account first!")
                    elif st.session_state.registered_users[clean_email]["password"] != pass_in:
                        st.error(
                            "❌ Incorrect password. Please try again or click **Forgot password?**")
                    else:
                        user_record = st.session_state.registered_users[clean_email]
                        st.session_state.user_profile = {
                            "name": user_record["name"], "provider": "DriftGuard Account"}
                        st.session_state.page_stage = "dashboard"
                        st.rerun()

            with tab_signup:
                new_name = st.text_input(
                    "Full Name", placeholder="Enter full name", label_visibility="collapsed", key="signup_name")
                new_email = st.text_input(
                    "Email Address", placeholder="Enter email address", label_visibility="collapsed", key="signup_email")
                new_pass = st.text_input("Create Password", type="password",
                                         placeholder="Create password (min 6 chars)", label_visibility="collapsed", key="signup_pass")
                if st.button("Create Account ➔", type="primary", use_container_width=True):
                    clean_new_email = new_email.strip().lower()
                    if not new_name.strip() or not clean_new_email or not new_pass.strip():
                        st.error(
                            "Please fill in your name, email, and password.")
                    elif "@" not in clean_new_email:
                        st.error("Please enter a valid email address.")
                    elif len(new_pass) < 6:
                        st.error("Password must be at least 6 characters long.")
                    elif clean_new_email in st.session_state.registered_users:
                        st.warning(
                            "Account already exists with this email. Please switch to **Log In**.")
                    else:
                        st.session_state.registered_users[clean_new_email] = {
                            "name": new_name.strip(),
                            "password": new_pass,
                        }
                        st.session_state.user_profile = {
                            "name": new_name.strip(), "provider": "DriftGuard Account"}
                        st.session_state.page_stage = "dashboard"
                        st.rerun()

            st.divider()
            b1, b2 = st.columns(2)
            with b1:
                if st.button("⬅️ Back to Intro", use_container_width=True):
                    st.session_state.page_stage = "landing"
                    st.rerun()
            with b2:
                if st.button("⚡ Quick Demo Access", use_container_width=True):
                    st.session_state.user_profile = {
                        "name": "Hackathon Judge", "provider": "Demo Mode"}
                    st.session_state.page_stage = "dashboard"
                    st.rerun()

        # ----------------------------------------------------------------------
        # SUB-VIEW 2: IN-APP GOOGLE ACCOUNT CHOOSER (NO EXTERNAL REDIRECT)
        # ----------------------------------------------------------------------
        elif st.session_state.auth_subpage == "google_picker":
            st.markdown(
                """
                <div style="background:#0F172A; border:1px solid #38BDF8; border-radius:16px; padding:20px; margin-bottom:14px;">
                    <div style="font-size:0.75rem; color:#38BDF8; font-weight:700; letter-spacing:0.1em;">GOOGLE ACCOUNT CHOOSER</div>
                    <h3 style="margin:4px 0 4px 0; color:#F8FAFC;">Choose an account</h3>
                    <p style="margin:0; color:#94A3B8; font-size:0.84rem;">to continue to <strong>DriftGuard AI</strong></p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            google_accounts = [
                ("Ramya Priya Makkina", "ramyapriyamakkina@gmail.com"),
                ("DriftGuard Builder", "singleinstance.aws@gmail.com"),
            ]
            for acc_name, acc_mail in google_accounts:
                if st.button(f"🔵 {acc_name}  ({acc_mail})", key=f"g_{acc_mail}", use_container_width=True):
                    st.session_state.user_profile = {
                        "name": acc_name, "provider": f"Google ({acc_mail})"}
                    st.session_state.page_stage = "dashboard"
                    st.rerun()

            custom_g = st.text_input("Or use another Google account:",
                                     placeholder="Enter your Gmail address", key="custom_g_mail")
            if st.button("Continue with Entered Gmail ➔", type="primary", use_container_width=True):
                if custom_g.strip() and "@" in custom_g:
                    g_display = custom_g.split("@")[0].title()
                    st.session_state.user_profile = {
                        "name": g_display, "provider": f"Google ({custom_g.strip()})"}
                    st.session_state.page_stage = "dashboard"
                    st.rerun()
                else:
                    st.error("Please enter a valid Gmail address.")

            if st.button("⬅️ Back to Welcome", use_container_width=True):
                st.session_state.auth_subpage = "login"
                st.rerun()

        # ----------------------------------------------------------------------
        # SUB-VIEW 3: IN-APP GITHUB ACCOUNT CHOOSER (NO EXTERNAL REDIRECT)
        # ----------------------------------------------------------------------
        elif st.session_state.auth_subpage == "github_picker":
            st.markdown(
                """
                <div style="background:#0F172A; border:1px solid #38BDF8; border-radius:16px; padding:20px; margin-bottom:14px;">
                    <div style="font-size:0.75rem; color:#38BDF8; font-weight:700; letter-spacing:0.1em;">GITHUB OAUTH AUTHORIZATION</div>
                    <h3 style="margin:4px 0 4px 0; color:#F8FAFC;">Select GitHub Account</h3>
                    <p style="margin:0; color:#94A3B8; font-size:0.84rem;">Authorize <strong>DriftGuard AI</strong> to access your profile</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            github_accounts = [
                ("ramyapriyamakkina", "Owner • Driftguard-AI"),
                ("SingleInstance-Dev", "Hackathon Solo Team"),
            ]
            for gh_user, gh_role in github_accounts:
                if st.button(f"🐙 @{gh_user}  —  {gh_role}", key=f"gh_{gh_user}", use_container_width=True):
                    st.session_state.user_profile = {
                        "name": gh_user, "provider": "GitHub OAuth"}
                    st.session_state.page_stage = "dashboard"
                    st.rerun()

            custom_gh = st.text_input(
                "Or enter GitHub username:", placeholder="Enter GitHub handle", key="custom_gh_user")
            if st.button("Authorize GitHub Handle ➔", type="primary", use_container_width=True):
                if custom_gh.strip():
                    st.session_state.user_profile = {
                        "name": custom_gh.strip(), "provider": "GitHub OAuth"}
                    st.session_state.page_stage = "dashboard"
                    st.rerun()
                else:
                    st.error("Please enter a GitHub username.")

            if st.button("⬅️ Back to Welcome", use_container_width=True):
                st.session_state.auth_subpage = "login"
                st.rerun()

        # ----------------------------------------------------------------------
        # SUB-VIEW 4: FORGOT PASSWORD? -> SEND CODE
        # ----------------------------------------------------------------------
        elif st.session_state.auth_subpage == "forgot":
            st.markdown(
                """
                <h2 style="margin:6px 0 4px 0; color:#F8FAFC; font-weight:800;">Forgot password?</h2>
                <p style="color:#94A3B8; font-size:0.88rem; margin-bottom:16px;">
                    Don't worry! It occurs. Please enter the email address linked with your account.
                </p>
                """,
                unsafe_allow_html=True,
            )
            fp_email = st.text_input("Email", placeholder="Enter registered e-mail",
                                     label_visibility="collapsed", key="fp_email_input")
            if st.button("Send Code", type="primary", use_container_width=True):
                clean_fp = fp_email.strip().lower()
                if not clean_fp:
                    st.error("Please enter your registered email address.")
                elif clean_fp not in st.session_state.registered_users:
                    st.error(
                        "⚠️ Email does not exist. Please create an account first!")
                else:
                    st.session_state.reset_target_email = clean_fp
                    st.session_state.auth_subpage = "reset"
                    st.rerun()

            if st.button("⬅️ Back to Log in", use_container_width=True):
                st.session_state.auth_subpage = "login"
                st.rerun()

        # ----------------------------------------------------------------------
        # SUB-VIEW 5: CREATE NEW PASSWORD -> VERIFICATION CODE + RESET
        # ----------------------------------------------------------------------
        elif st.session_state.auth_subpage == "reset":
            st.markdown(
                """
                <h2 style="margin:6px 0 4px 0; color:#F8FAFC; font-weight:800;">Create new password</h2>
                <p style="color:#94A3B8; font-size:0.84rem; margin-bottom:14px;">
                    6–32 characters, including at least three types of characters: numbers, uppercase or lowercase letters, and symbols.
                </p>
                """,
                unsafe_allow_html=True,
            )
            st.info(
                f"Verification code sent to **{st.session_state.reset_target_email}** "
                f"(Code: `{st.session_state.generated_otp}`)"
            )
            otp_in = st.text_input("Verification Code", placeholder="Correct verification code",
                                   label_visibility="collapsed", key="otp_input")
            new_pw1 = st.text_input("New Password", type="password",
                                    placeholder="Enter password", label_visibility="collapsed", key="new_pw1")
            new_pw2 = st.text_input("Confirm Password", type="password",
                                    placeholder="Confirm password", label_visibility="collapsed", key="new_pw2")

            if st.button("Reset Password", type="primary", use_container_width=True):
                if otp_in.strip() != st.session_state.generated_otp:
                    st.error(
                        "❌ Invalid verification code. Please enter the code shown above.")
                elif len(new_pw1) < 6:
                    st.error("New password must be at least 6 characters.")
                elif new_pw1 != new_pw2:
                    st.error(
                        "Passwords do not match. Please confirm your password.")
                else:
                    st.session_state.registered_users[st.session_state.reset_target_email]["password"] = new_pw1
                    st.success(
                        "✅ Password updated! Please log in with your new password.")
                    st.session_state.auth_subpage = "login"
                    st.rerun()

            if st.button("⬅️ Back", use_container_width=True):
                st.session_state.auth_subpage = "forgot"
                st.rerun()
    st.stop()


# ==============================================================================
# STAGE 3: MAIN 3D DRIFTGUARD AI CONSOLE
# ==============================================================================
st.markdown(
    """
    <style>
    @keyframes float3d {
        0%, 100% { transform: translateY(0px); }
        50% { transform: translateY(-4px); }
    }
    .portal-3d {
        background: radial-gradient(circle at 20% 50%, #172554 0%, #0F172A 55%, #070B14 100%);
        border: 1px solid #38BDF8;
        border-radius: 16px;
        padding: 22px 26px;
        margin-bottom: 20px;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 24px;
        animation: pulseGlow 4s infinite ease-in-out;
    }
    .scene-3d {
        width: 86px;
        height: 86px;
        perspective: 500px;
        flex-shrink: 0;
        margin-right: 14px;
    }
    .metric-card {
        background: linear-gradient(145deg, #111827 0%, #1E293B 100%);
        border: 1px solid #334155;
        border-bottom: 4px solid #38BDF8;
        border-radius: 14px;
        padding: 18px;
        text-align: center;
        box-shadow: 0 10px 25px rgba(0, 0, 0, 0.5), inset 0 1px 0 rgba(255, 255, 255, 0.1);
        transition: transform 0.25s ease, box-shadow 0.25s ease;
    }
    .metric-card:hover {
        transform: perspective(800px) rotateX(6deg) translateY(-5px);
        box-shadow: 0 16px 32px rgba(56, 189, 248, 0.28);
        border-color: #38BDF8;
    }
    .metric-title {
        font-size: 0.78rem;
        color: #94A3B8;
        text-transform: uppercase;
        letter-spacing: 0.09em;
    }
    .metric-value {
        font-size: 2.1rem;
        font-weight: 800;
        margin-top: 6px;
    }
    .pipeline-3d-bar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 10px;
        background: linear-gradient(90deg, #0F172A, #1E293B, #0F172A);
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 12px 18px;
        margin: 10px 0 18px 0;
        box-shadow: 0 8px 20px rgba(0,0,0,0.45);
    }
    .pipe-node {
        flex: 1;
        text-align: center;
        padding: 8px 10px;
        border-radius: 8px;
        background: rgba(56, 189, 248, 0.12);
        border: 1px solid rgba(56, 189, 248, 0.45);
        font-size: 0.82rem;
        font-weight: 700;
        color: #E0F2FE;
        animation: float3d 3s infinite ease-in-out;
    }
    .ai-box {
        background: linear-gradient(145deg, #0F172A 0%, #172033 100%);
        border: 1px solid #1E3A5F;
        border-left: 4px solid #38BDF8;
        border-bottom: 3px solid #1E3A5F;
        border-radius: 12px;
        padding: 18px 20px;
        line-height: 1.65;
        font-size: 0.95rem;
        box-shadow: 0 10px 24px rgba(0, 0, 0, 0.45);
    }
    .ai-box code {
        background-color: #1E293B;
        color: #38BDF8;
        padding: 2px 6px;
        border-radius: 4px;
        font-weight: 600;
    }
    .heal-3d-card {
        background: linear-gradient(135deg, #064E3B 0%, #0F172A 100%);
        border: 1px solid #22C55E;
        border-bottom: 4px solid #22C55E;
        border-radius: 12px;
        padding: 16px 20px;
        margin-top: 12px;
        box-shadow: 0 10px 25px rgba(34, 197, 94, 0.25);
    }
    .vault-3d {
        background: linear-gradient(145deg, #0B1120 0%, #111827 100%);
        border: 1px solid #1E3A5F;
        border-bottom: 4px solid #38BDF8;
        border-radius: 14px;
        padding: 16px 20px;
        box-shadow: 0 14px 30px rgba(0, 0, 0, 0.55), inset 0 1px 0 rgba(56, 189, 248, 0.25);
        margin-bottom: 14px;
    }
    .s3-node-3d {
        background: linear-gradient(135deg, #0F172A 0%, #1E293B 100%);
        border: 1px solid #38BDF8;
        border-left: 4px solid #22C55E;
        border-radius: 10px;
        padding: 10px 14px;
        margin-bottom: 8px;
        box-shadow: 0 6px 16px rgba(56, 189, 248, 0.15);
        transition: transform 0.2s ease;
    }
    .s3-node-3d:hover {
        transform: perspective(700px) rotateX(4deg) translateY(-2px);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def format_ai_html(text: str) -> str:
    html = re.sub(r"\*\*(.*?)\*\*", r"<strong>\1</strong>", text)
    html = re.sub(r"`(.*?)`", r"<code>\1</code>", html)
    return html.replace("\n\n", "<br><br>").replace("\n", "<br>")


aws_info = bootstrap_aws_resources()
user_info = st.session_state.user_profile or {
    "name": "Builder", "provider": "Session"}

# ------------------------------------------------------------------------------
# SIDEBAR
# ------------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <style>
        [data-testid="stSidebar"] {
            min-width: 315px !important;
            max-width: 315px !important;
            background: linear-gradient(180deg, #090E1C 0%, #050811 100%);
            border-right: 1px solid rgba(56, 189, 248, 0.3);
            box-shadow: 6px 0 28px rgba(0, 0, 0, 0.65);
        }
        [data-testid="stSidebar"] > div:first-child {
            background: radial-gradient(circle at 15% 10%, #172554 0%, #090E1C 45%, #050811 100%) !important;
        }
        [data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
            padding: 1.2rem 1.25rem 2rem 1.25rem !important;
        }
        [data-testid="stHeader"] {
            background: rgba(5, 8, 17, 0.75) !important;
            backdrop-filter: blur(10px);
        }
        [data-testid="stSidebarHeader"],
        [data-testid="stSidebarCollapseButton"],
        [data-testid="collapsedControl"] {
            opacity: 1 !important;
            visibility: visible !important;
            display: flex !important;
        }
        [data-testid="collapsedControl"],
        [data-testid="stSidebarCollapseButton"] button {
            background: linear-gradient(135deg, #0F172A 0%, #1E293B 100%) !important;
            border: 1px solid #38BDF8 !important;
            border-radius: 10px !important;
            color: #38BDF8 !important;
            box-shadow: 0 0 14px rgba(56, 189, 248, 0.45) !important;
            opacity: 1 !important;
            visibility: visible !important;
        }
        [data-testid="collapsedControl"] svg,
        [data-testid="stSidebarCollapseButton"] svg {
            fill: #38BDF8 !important;
            color: #38BDF8 !important;
            width: 20px !important;
            height: 20px !important;
        }
        @keyframes shieldFloat3d {
            0%, 100% { transform: perspective(500px) rotateY(-10deg) translateY(0px); }
            50% { transform: perspective(500px) rotateY(10deg) translateY(-4px); }
        }
        .sidebar-logo-3d {
            display: flex;
            align-items: center;
            gap: 12px;
            padding: 14px 16px;
            border-radius: 14px;
            background: linear-gradient(145deg, #0F172A 0%, #1E293B 100%);
            border: 1px solid rgba(56, 189, 248, 0.45);
            border-bottom: 3px solid #38BDF8;
            box-shadow: 0 10px 22px rgba(56, 189, 248, 0.18);
            margin-bottom: 14px;
        }
        .shield-svg-3d {
            animation: shieldFloat3d 4s infinite ease-in-out;
        }
        .aws-pod-3d {
            background: linear-gradient(135deg, #064E3B 0%, #0F172A 100%);
            border: 1px solid #22C55E;
            border-bottom: 3px solid #22C55E;
            border-radius: 12px;
            padding: 14px 16px;
            box-shadow: 0 8px 20px rgba(34, 197, 94, 0.22);
            margin-bottom: 16px;
            line-height: 1.55;
        }
        .arch-card-3d {
            background: linear-gradient(135deg, #0F172A 0%, #1E293B 100%);
            border: 1px solid #334155;
            border-left: 3px solid #38BDF8;
            border-bottom: 3px solid #1E3A5F;
            border-radius: 10px;
            padding: 10px 14px;
            margin-bottom: 10px;
            font-size: 0.88rem;
            color: #E2E8F0;
            box-shadow: 0 6px 14px rgba(0, 0, 0, 0.45);
            transition: transform 0.2s ease, border-color 0.2s ease;
        }
        .arch-card-3d:hover {
            transform: perspective(600px) rotateX(6deg) translateX(4px);
            border-color: #38BDF8;
        }
        </style>
        <div class="sidebar-logo-3d">
            <svg class="shield-svg-3d" width="38" height="42" viewBox="0 0 38 42" xmlns="http://www.w3.org/2000/svg">
                <path d="M19 2 L35 8 V20 C35 30 28 37 19 40 C10 37 3 30 3 20 V8 Z"
                      fill="rgba(56,189,248,0.2)" stroke="#38BDF8" stroke-width="2"/>
                <path d="M12 20 L17 25 L27 14" fill="none" stroke="#22C55E" stroke-width="3"
                      stroke-linecap="round" stroke-linejoin="round"/>
            </svg>
            <div>
                <div style="font-size:1.15rem; font-weight:800; color:#F8FAFC;">DriftGuard AI</div>
                <div style="font-size:0.68rem; color:#38BDF8; font-weight:700; letter-spacing:0.12em;">3D WINTER ML SHIELD</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.caption(f"👤 Signed in as {user_info['name']} ({user_info['provider']})")

    if aws_info["connected"]:
        st.markdown(
            f"""
            <div class="aws-pod-3d">
                <div style="font-weight:800; color:#22C55E;">🟢 AWS Cloud Active</div>
                <div style="font-size:0.85rem; color:#E2E8F0;">🪣 S3: {aws_info['bucket']}</div>
                <div style="font-size:0.85rem; color:#E2E8F0;">🗄️ DB: {aws_info['table']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### 1. Pipeline Data Source")
    data_mode = st.radio(
        "Select source:",
        ["❄️ Winter Holiday Surge (Demo)", "Upload Custom CSV Files"],
        index=0,
        key="pipeline_source_radio",
    )

    baseline_df = None
    prod_df = None
    dataset_label = "winter_holiday_batch.csv"

    if data_mode == "❄️ Winter Holiday Surge (Demo)":
        if os.path.exists("sample_data/baseline_train.csv") and os.path.exists("sample_data/prod_corrupted.csv"):
            baseline_df = pd.read_csv("sample_data/baseline_train.csv")
            prod_df = pd.read_csv("sample_data/prod_corrupted.csv")
            st.caption("✅ Winter ETA Dataset Ready (1,000 rows)")
        else:
            st.error("Run python generate_samples.py first!")
    else:
        base_file = st.file_uploader(
            "Upload Baseline CSV (train.csv)", type=["csv"])
        prod_file = st.file_uploader(
            "Upload Production Batch CSV", type=["csv"])
        if base_file and prod_file:
            baseline_df = pd.read_csv(base_file)
            prod_df = pd.read_csv(prod_file)
            dataset_label = prod_file.name

    st.divider()
    st.markdown("### 2. 3D AWS Stack")
    st.markdown(
        """
        <div class="arch-card-3d">🪣 <b>Amazon S3</b> • Batch Storage</div>
        <div class="arch-card-3d">⚡ <b>AWS Lambda</b> • Event Trigger</div>
        <div class="arch-card-3d">🧠 <b>Amazon Bedrock</b> • GenAI Root Cause</div>
        <div class="arch-card-3d">🗄️ <b>Amazon DynamoDB</b> • Audit Vault</div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()
    if st.button("🚪 Sign Out / 3D Portal", use_container_width=True):
        st.session_state.page_stage = "landing"
        st.rerun()

# ------------------------------------------------------------------------------
# HERO BANNER
# ------------------------------------------------------------------------------
st.markdown(
    """
    <div class="portal-3d">
        <div style="flex:1;">
            <div style="display:inline-block; padding:3px 14px; border-radius:999px; background:rgba(56,189,248,0.16); border:1px solid #38BDF8; color:#38BDF8; font-size:0.72rem; font-weight:700; letter-spacing:0.12em; margin-bottom:8px;">
                ❄️ AWS WINTER HACKS • AUTONOMOUS 3D ML SHIELD
            </div>
            <h1 style="margin:0; font-size:2.2rem; font-weight:900; background:linear-gradient(90deg, #FFFFFF, #38BDF8, #818CF8); -webkit-background-clip:text; -webkit-text-fill-color:transparent;">
                DriftGuard AI — 3D Reliability Console
            </h1>
            <p style="margin:6px 0 0 0; color:#CBD5E1; font-size:0.95rem;">
                Real-time 3D statistical drift topology, GenAI root-cause diagnosis, and 1-click self-healing for winter logistics pipelines.
            </p>
        </div>
        <div class="scene-3d">
            <div class="cube-3d">
                <div class="face front">AWS S3</div>
                <div class="face back">3D DRIFT</div>
                <div class="face right">BEDROCK</div>
                <div class="face left">LAMBDA</div>
                <div class="face top">DYNAMO</div>
                <div class="face bottom">HEAL AI</div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------------------
# RUN SCAN
# ------------------------------------------------------------------------------
if baseline_df is not None and prod_df is not None:
    if st.button("🚀 Run S3 Ingestion, 3D Drift Scan & AI Diagnosis", type="primary", use_container_width=True):
        with st.spinner("Ingesting batch to Amazon S3, computing 3D drift manifold & logging to DynamoDB..."):
            s3_res = upload_csv_to_s3(prod_df.to_csv(
                index=False).encode("utf-8"), dataset_label)
            report = analyze_drift(baseline_df, prod_df)
            ai_res = generate_bedrock_diagnosis(report)
            ddb_res = log_scan_to_dynamodb(dataset_label, report)

            st.session_state.latest_report = report
            st.session_state.latest_ai = ai_res
            st.session_state.latest_s3 = s3_res
            st.session_state.latest_ddb = ddb_res
            st.session_state.healed_df = None
            st.session_state.heal_actions = []

    if "latest_report" in st.session_state:
        report = st.session_state.latest_report
        ai_res = st.session_state.latest_ai
        ddb_res = st.session_state.latest_ddb

        heal_state = (
            "4. S3 Healed Synced ✅"
            if st.session_state.healed_df is not None
            else "4. Ready for Auto-Heal 🩹"
        )

        # Pipeline progress bar
        st.markdown(
            f"""
            <div class="pipeline-3d-bar">
                <div class="pipe-node">1. Amazon S3 Ingested ✅</div>
                <div style="color:#38BDF8;">➔</div>
                <div class="pipe-node">2. KS-Test &amp; 3D Scan ✅</div>
                <div style="color:#38BDF8;">➔</div>
                <div class="pipe-node">3. DynamoDB ({ddb_res['item']['scan_id']}) ✅</div>
                <div style="color:#38BDF8;">➔</div>
                <div class="pipe-node">{heal_state}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Metric cards
        score = report["health_score"]
        score_color = "#22C55E" if score >= 80 else (
            "#F59E0B" if score >= 50 else "#EF4444")

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(
                f'<div class="metric-card"><div class="metric-title">Data Health Score</div>'
                f'<div class="metric-value" style="color:{score_color};">{score} / 100</div></div>',
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                f'<div class="metric-card"><div class="metric-title">Pipeline Status</div>'
                f'<div class="metric-value" style="color:{score_color};">{report["status"]}</div></div>',
                unsafe_allow_html=True,
            )
        with c3:
            st.markdown(
                f'<div class="metric-card"><div class="metric-title">Drifted Features</div>'
                f'<div class="metric-value" style="color:#F59E0B;">{report["drifted_count"]} / {report["total_features"]}</div></div>',
                unsafe_allow_html=True,
            )
        with c4:
            st.markdown(
                f'<div class="metric-card"><div class="metric-title">Avg Null Anomaly</div>'
                f'<div class="metric-value" style="color:#EF4444;">+{report["avg_null_spike"]}%</div></div>',
                unsafe_allow_html=True,
            )

        st.markdown("---")

        left_col, right_col = st.columns([1.05, 1.25])

        # ---------------- LEFT: AI diagnosis + self-healing ----------------
        with left_col:
            st.subheader("🧠 GenAI Root-Cause Diagnosis")
            st.caption(f"Engine: {ai_res['source']}")
            st.markdown(
                f'<div class="ai-box">{format_ai_html(ai_res["diagnosis"])}</div>',
                unsafe_allow_html=True,
            )

            st.markdown("### 🩹 Autonomous 3D Self-Healing")
            if st.button("✨ Auto-Heal Corrupted Batch & Sync to S3", use_container_width=True):
                healed_df, actions = heal_dataset(baseline_df, prod_df)
                healed_s3 = upload_csv_to_s3(
                    healed_df.to_csv(index=False).encode("utf-8"),
                    f"healed_{dataset_label}",
                    folder="healed-batches",
                )
                st.session_state.healed_df = healed_df
                st.session_state.heal_actions = actions
                st.session_state.healed_s3_uri = healed_s3["uri"]

            if st.session_state.healed_df is not None:
                post_heal_report = analyze_drift(
                    baseline_df, st.session_state.healed_df)
                st.markdown(
                    f"""
                    <div class="heal-3d-card">
                        <div style="font-weight:800; color:#22C55E;">✅ Autonomous Self-Healing Complete • Synced to Amazon S3</div>
                        <div style="margin-top:6px; color:#E2E8F0;">
                            Health Score: <b>{report['health_score']}/100</b> ➔
                            <b style="color:#22C55E;">{post_heal_report['health_score']}/100</b>
                            ({post_heal_report['status']})
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                for act in st.session_state.heal_actions:
                    st.markdown(f"- {act}")

                csv_buffer = st.session_state.healed_df.to_csv(
                    index=False).encode("utf-8")
                st.download_button(
                    label="⬇️ Download Repaired Production CSV",
                    data=csv_buffer,
                    file_name=f"healed_{dataset_label}",
                    mime="text/csv",
                    use_container_width=True,
                )

        # ---------------- RIGHT: feature table + inspector ----------------
        with right_col:
            st.subheader("📊 Feature-Level Drift Breakdown")
            st.caption(
                "👆 Click any feature row below (or use the selector) to inspect live telemetry & charts.")

            feat_df = pd.DataFrame(report["features"])
            display_df = feat_df[
                ["feature", "type", "drifted", "drift_score",
                    "base_summary", "prod_summary", "reason"]
            ].copy()
            display_df.columns = ["Feature", "Type", "Drifted",
                                  "Drift Score", "Baseline", "Production", "Diagnosis"]

            table_event = st.dataframe(
                display_df,
                use_container_width=True,
                hide_index=True,
                on_select="rerun",
                selection_mode="single-row",
            )

            feature_names = [f["feature"] for f in report["features"]]
            selected_idx = 0
            if table_event and table_event.selection and table_event.selection.rows:
                selected_idx = table_event.selection.rows[0]

            selected_feat = st.selectbox(
                "🔍 Active Feature Inspector:",
                feature_names,
                index=selected_idx,
            )

            active_meta = next(
                f for f in report["features"] if f["feature"] == selected_feat)
            badge_color = "#EF4444" if active_meta["drifted"] else "#22C55E"
            badge_text = "DRIFT DETECTED" if active_meta["drifted"] else "HEALTHY"

            st.markdown(
                f"""
                <div class="ai-box" style="margin-bottom:12px;">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
                        <b style="font-size:1.05rem;">{selected_feat} ({active_meta['type']})</b>
                        <span style="background:{badge_color}22; color:{badge_color}; border:1px solid {badge_color}; padding:2px 12px; border-radius:999px; font-size:0.72rem; font-weight:800;">
                            {badge_text} • Score: {active_meta['drift_score']}
                        </span>
                    </div>
                    <div style="font-size:0.86rem; color:#CBD5E1;">
                        <b>Baseline:</b> {active_meta['base_summary']} &nbsp;|&nbsp;
                        <b>Production:</b> {active_meta['prod_summary']} &nbsp;|&nbsp;
                        {active_meta['reason']}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if pd.api.types.is_numeric_dtype(baseline_df[selected_feat]):
                fig = go.Figure()
                fig.add_trace(
                    go.Box(
                        x=baseline_df[selected_feat].dropna(),
                        name="Baseline (Train)",
                        marker_color="#22C55E",
                        boxmean=True,
                    )
                )
                fig.add_trace(
                    go.Box(
                        x=prod_df[selected_feat].dropna(),
                        name="Production Batch",
                        marker_color="#EF4444",
                        boxmean=True,
                    )
                )
                if st.session_state.healed_df is not None:
                    fig.add_trace(
                        go.Box(
                            x=st.session_state.healed_df[selected_feat].dropna(
                            ),
                            name="Self-Healed Batch",
                            marker_color="#38BDF8",
                            boxmean=True,
                        )
                    )
                fig.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="#070B14",
                    plot_bgcolor="#111827",
                    height=290,
                    xaxis_type="log",
                    xaxis_title=f"{selected_feat} (Log Scale for Clear Comparison)",
                    margin=dict(l=20, r=20, t=15, b=25),
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                b_counts = baseline_df[selected_feat].fillna(
                    "MISSING").value_counts(normalize=True).reset_index()
                b_counts.columns = [selected_feat, "Proportion"]
                b_counts["Dataset"] = "Baseline"

                p_counts = prod_df[selected_feat].fillna(
                    "MISSING").value_counts(normalize=True).reset_index()
                p_counts.columns = [selected_feat, "Proportion"]
                p_counts["Dataset"] = "Production"

                frames = [b_counts, p_counts]
                if st.session_state.healed_df is not None:
                    h_counts = (
                        st.session_state.healed_df[selected_feat]
                        .fillna("MISSING")
                        .value_counts(normalize=True)
                        .reset_index()
                    )
                    h_counts.columns = [selected_feat, "Proportion"]
                    h_counts["Dataset"] = "Self-Healed"
                    frames.append(h_counts)

                comb = pd.concat(frames)
                fig = px.bar(
                    comb,
                    x=selected_feat,
                    y="Proportion",
                    color="Dataset",
                    barmode="group",
                    color_discrete_map={
                        "Baseline": "#22C55E",
                        "Production": "#EF4444",
                        "Self-Healed": "#38BDF8",
                    },
                    template="plotly_dark",
                )
                fig.update_layout(
                    paper_bgcolor="#070B14",
                    plot_bgcolor="#111827",
                    height=290,
                    margin=dict(l=20, r=20, t=15, b=25),
                )
                st.plotly_chart(fig, use_container_width=True)

        # ---------------- 3D FEATURE-SPACE TOPOLOGY ----------------
        st.markdown("---")
        st.subheader("🧊 3D Feature-Space Drift & Self-Healing Topology")
        st.caption(
            "Rotate and zoom the 3D manifold to inspect how corrupted production points (Red) diverge "
            "from Baseline (Green) and snap back after Auto-Heal (Cyan)."
        )

        num_cols = [
            c
            for c in baseline_df.columns
            if c in prod_df.columns
            and not c.lower().endswith("_id")
            and pd.api.types.is_numeric_dtype(baseline_df[c])
        ]

        if len(num_cols) >= 3:
            x_col, y_col, z_col = num_cols[0], num_cols[1], num_cols[2]
            b_sample = baseline_df[[x_col, y_col, z_col]].dropna().head(120)
            p_sample = prod_df[[x_col, y_col, z_col]].dropna().head(120)

            fig3d = go.Figure()
            fig3d.add_trace(
                go.Scatter3d(
                    x=b_sample[x_col],
                    y=b_sample[y_col],
                    z=b_sample[z_col],
                    mode="markers",
                    name="Baseline (Healthy)",
                    marker=dict(size=4.5, color="#22C55E", opacity=0.8),
                )
            )
            fig3d.add_trace(
                go.Scatter3d(
                    x=p_sample[x_col],
                    y=p_sample[y_col],
                    z=p_sample[z_col],
                    mode="markers",
                    name="Production (Drifted)",
                    marker=dict(size=5.5, color="#EF4444",
                                symbol="diamond", opacity=0.85),
                )
            )
            if st.session_state.healed_df is not None:
                h_sample = st.session_state.healed_df[[
                    x_col, y_col, z_col]].dropna().head(120)
                fig3d.add_trace(
                    go.Scatter3d(
                        x=h_sample[x_col],
                        y=h_sample[y_col],
                        z=h_sample[z_col],
                        mode="markers",
                        name="Self-Healed Batch",
                        marker=dict(size=5, color="#38BDF8", opacity=0.85),
                    )
                )

            fig3d.update_layout(
                template="plotly_dark",
                paper_bgcolor="#070B14",
                height=440,
                margin=dict(l=0, r=0, t=10, b=0),
                scene=dict(
                    xaxis=dict(title=x_col, type="log",
                               backgroundcolor="#0F172A", gridcolor="#1E293B"),
                    yaxis=dict(title=y_col, backgroundcolor="#0F172A",
                               gridcolor="#1E293B"),
                    zaxis=dict(title=z_col, backgroundcolor="#0F172A",
                               gridcolor="#1E293B"),
                ),
            )
            st.plotly_chart(fig3d, use_container_width=True)

        # ---------------- AWS VAULTS ----------------
        st.markdown("---")
        st.subheader("🛸 3D AWS Cloud Storage & Audit Vaults")

        tab1, tab2 = st.tabs(
            ["🗄️ 3D Amazon DynamoDB Audit Vault", "🪣 3D Amazon S3 Bucket Vault"])

        with tab1:
            ddb_rows = fetch_dynamodb_history()
            if ddb_rows:
                ddb_df = pd.DataFrame(ddb_rows)
                ddb_df["Run #"] = range(len(ddb_df), 0, -1)

                fig_ddb3d = go.Figure(
                    data=[
                        go.Scatter3d(
                            x=ddb_df["Run #"],
                            y=ddb_df["health_score"],
                            z=ddb_df["drifted_count"],
                            mode="markers+lines",
                            text=ddb_df["scan_id"],
                            marker=dict(
                                size=8,
                                color=ddb_df["health_score"],
                                colorscale="RdYlGn",
                                cmin=0,
                                cmax=100,
                                opacity=0.9,
                            ),
                            line=dict(color="#38BDF8", width=3),
                        )
                    ]
                )
                fig_ddb3d.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="#070B14",
                    height=300,
                    margin=dict(l=0, r=0, t=10, b=0),
                    scene=dict(
                        xaxis=dict(
                            title="Scan Run", backgroundcolor="#0F172A", gridcolor="#1E293B"),
                        yaxis=dict(title="Health Score", range=[
                                   0, 100], backgroundcolor="#0F172A", gridcolor="#1E293B"),
                        zaxis=dict(title="Drifted Features",
                                   backgroundcolor="#0F172A", gridcolor="#1E293B"),
                    ),
                )
                st.plotly_chart(fig_ddb3d, use_container_width=True)
                st.markdown('<div class="vault-3d">', unsafe_allow_html=True)
                st.dataframe(ddb_df.drop(
                    columns=["Run #"]), use_container_width=True, hide_index=True)
                st.markdown("</div>", unsafe_allow_html=True)
            else:
                st.caption("No scans recorded in DynamoDB yet.")

        with tab2:
            s3_rows = list_s3_objects()
            if s3_rows:
                s3_df = pd.DataFrame(s3_rows)
                s3_df["Object #"] = range(len(s3_df), 0, -1)
                s3_df["Stage"] = s3_df["S3 Object Key"].apply(
                    lambda k: "Healed Batch" if k.startswith(
                        "healed-") else "Raw Batch"
                )
                s3_df["Stage Code"] = s3_df["Stage"].map(
                    {"Raw Batch": 1, "Healed Batch": 2})

                fig_s3_3d = go.Figure(
                    data=[
                        go.Scatter3d(
                            x=s3_df["Object #"],
                            y=s3_df["Size (KB)"],
                            z=s3_df["Stage Code"],
                            mode="markers+lines",
                            text=s3_df["S3 Object Key"],
                            marker=dict(
                                size=9,
                                color=s3_df["Stage Code"],
                                colorscale=[[0, "#F59E0B"], [1, "#38BDF8"]],
                                symbol="diamond",
                                opacity=0.95,
                            ),
                            line=dict(color="#38BDF8", width=3),
                        )
                    ]
                )
                fig_s3_3d.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="#070B14",
                    height=290,
                    margin=dict(l=0, r=0, t=10, b=0),
                    scene=dict(
                        xaxis=dict(
                            title="Upload #", backgroundcolor="#0F172A", gridcolor="#1E293B"),
                        yaxis=dict(
                            title="Size (KB)", backgroundcolor="#0F172A", gridcolor="#1E293B"),
                        zaxis=dict(
                            title="Pipeline Stage",
                            tickvals=[1, 2],
                            ticktext=["Raw S3", "Healed S3"],
                            backgroundcolor="#0F172A",
                            gridcolor="#1E293B",
                        ),
                    ),
                )
                st.plotly_chart(fig_s3_3d, use_container_width=True)

                for obj in s3_rows:
                    st.markdown(
                        f"""
                        <div class="s3-node-3d">
                            <b>📦 {obj['S3 Object Key']}</b><br>
                            <span style="color:#94A3B8; font-size:0.82rem;">{obj['Size (KB)']} KB • {obj['Last Modified']}</span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                st.markdown('<div class="vault-3d">', unsafe_allow_html=True)
                st.dataframe(pd.DataFrame(s3_rows),
                             use_container_width=True, hide_index=True)
                st.markdown("</div>", unsafe_allow_html=True)
            else:
                st.caption("No objects uploaded to S3 yet.")
else:
    st.info(
        "👈 Select Winter Holiday Surge or upload your CSV files in the sidebar to begin.")
