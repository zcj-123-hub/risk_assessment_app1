import base64
import hashlib
import os
from dataclasses import dataclass
from datetime import datetime
from io import BytesIO
from typing import Dict, List, Optional

import pandas as pd
import plotly.express as px
import streamlit as st

try:
    import tenseal as ts
    CKKS_AVAILABLE = True
except Exception:
    ts = None
    CKKS_AVAILABLE = False

try:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    PDF_AVAILABLE = True
except Exception:
    PDF_AVAILABLE = False


# =========================
# 页面配置
# =========================
st.set_page_config(
    page_title="智能信贷风险评估系统（隐私增强版）",
    page_icon="🔐",
    layout="wide",
)

APP_TITLE = "智能信贷风险评估系统"
DATA_FILE = "risk_records.csv"

DEFAULT_USERS = {
    "user": {
        "password_hash": hashlib.sha256("123456".encode("utf-8")).hexdigest(),
        "role": "user",
        "name": "普通用户",
    },
    "admin": {
        "password_hash": hashlib.sha256("admin123".encode("utf-8")).hexdigest(),
        "role": "admin",
        "name": "系统管理员",
    },
}


# =========================
# 页面样式
# =========================
st.markdown(
    """
    <style>
        .main {
            background: linear-gradient(180deg, #f7fbff 0%, #edf4ff 100%);
        }
        .hero-card {
            padding: 1.4rem 1.6rem;
            border-radius: 20px;
            background: linear-gradient(135deg, #173b8f 0%, #3c78ff 100%);
            color: white;
            box-shadow: 0 12px 30px rgba(50, 90, 200, 0.22);
            margin-bottom: 1rem;
        }
        .metric-card {
            background: white;
            border-radius: 18px;
            padding: 1rem 1.1rem;
            box-shadow: 0 8px 24px rgba(0,0,0,0.06);
            border: 1px solid rgba(60,120,255,0.08);
        }
        .result-good {
            padding: 1rem 1.2rem;
            border-radius: 16px;
            background: #eafaf1;
            border: 1px solid #b5e3c5;
            color: #155b2f;
            font-weight: 700;
        }
        .result-mid {
            padding: 1rem 1.2rem;
            border-radius: 16px;
            background: #fff8e8;
            border: 1px solid #f0d48a;
            color: #7a5a00;
            font-weight: 700;
        }
        .result-bad {
            padding: 1rem 1.2rem;
            border-radius: 16px;
            background: #fff0f0;
            border: 1px solid #f0b0b0;
            color: #8a1f1f;
            font-weight: 700;
        }
        .login-card {
            background: white;
            border-radius: 20px;
            padding: 1.4rem;
            box-shadow: 0 10px 28px rgba(0,0,0,0.08);
            border: 1px solid rgba(60,120,255,0.10);
        }
        .small-note {
            color: #4f5b76;
            font-size: 0.95rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================
# 数据结构
# =========================
@dataclass
class RiskResult:
    score: int
    level: str
    decision: str
    lending_eligibility: str
    monthly_payment: float
    debt_ratio: float
    explanation: List[str]


# =========================
# 认证与会话
# =========================
def hash_password(password: str) -> str:
    return hashlib.sha256(password.encode("utf-8")).hexdigest()


def init_session():
    if "authenticated" not in st.session_state:
        st.session_state.authenticated = False
    if "username" not in st.session_state:
        st.session_state.username = ""
    if "role" not in st.session_state:
        st.session_state.role = ""
    if "display_name" not in st.session_state:
        st.session_state.display_name = ""
    if "latest_payload" not in st.session_state:
        st.session_state.latest_payload = None
    if "latest_result" not in st.session_state:
        st.session_state.latest_result = None
    if "latest_encrypted_score" not in st.session_state:
        st.session_state.latest_encrypted_score = None


def login(username: str, password: str) -> bool:
    user = DEFAULT_USERS.get(username)
    if not user:
        return False
    if hash_password(password) != user["password_hash"]:
        return False
    st.session_state.authenticated = True
    st.session_state.username = username
    st.session_state.role = user["role"]
    st.session_state.display_name = user["name"]
    return True


def logout():
    st.session_state.authenticated = False
    st.session_state.username = ""
    st.session_state.role = ""
    st.session_state.display_name = ""
    st.session_state.latest_payload = None
    st.session_state.latest_result = None
    st.session_state.latest_encrypted_score = None


# =========================
# 风控核心逻辑
# =========================
def monthly_payment(principal: float, annual_rate: float, years: int) -> float:
    months = years * 12
    r = annual_rate / 12
    if r == 0:
        return principal / months
    return principal * (r * (1 + r) ** months) / ((1 + r) ** months - 1)


def create_ckks_context():
    if not CKKS_AVAILABLE:
        return None
    context = ts.context(
        ts.SCHEME_TYPE.CKKS,
        poly_modulus_degree=8192,
        coeff_mod_bit_sizes=[60, 40, 40, 60],
    )
    context.global_scale = 2 ** 40
    context.generate_galois_keys()
    context.generate_relin_keys()
    return context


def encrypt_sensitive_profile(context, payload: Dict[str, float]) -> Dict[str, str]:
    encrypted = {}
    for key, value in payload.items():
        vec = ts.ckks_vector(context, [float(value)])
        encrypted[key] = base64.b64encode(vec.serialize()).decode("utf-8")
    return encrypted


def build_normalized_features(
    debt_ratio: float,
    credit_score: int,
    late_payments: int,
    employment_years: float,
    guarantee_ratio: float,
    income_multiple: float,
    age: int,
) -> Dict[str, float]:
    return {
        "debt_ratio": min(1.0, max(0.0, debt_ratio)),
        "credit_score": min(1.0, max(0.0, (credit_score - 300) / 550)),
        "late_payments": min(1.0, max(0.0, late_payments / 10)),
        "employment_years": min(1.0, max(0.0, employment_years / 10)),
        "guarantee_ratio": min(1.0, max(0.0, guarantee_ratio)),
        "income_multiple": min(1.0, max(0.0, income_multiple / 8)),
        "age_factor": 1.0 if 25 <= age <= 50 else 0.65,
    }


def encrypted_linear_risk_score(context, normalized_features: Dict[str, float]) -> float:
    weights = {
        "debt_ratio": -35.0,
        "credit_score": 22.0,
        "late_payments": -18.0,
        "employment_years": 10.0,
        "guarantee_ratio": 12.0,
        "income_multiple": -15.0,
        "age_factor": 6.0,
    }
    enc_sum = ts.ckks_vector(context, [60.0])
    for key, weight in weights.items():
        enc_value = ts.ckks_vector(context, [float(normalized_features[key])])
        enc_sum = enc_sum + (enc_value * weight)
    score = enc_sum.decrypt()[0]
    return max(0, min(100, round(score)))


def calculate_risk(
    loan_amount: float,
    loan_years: int,
    annual_income: float,
    monthly_expense: float,
    existing_debt: float,
    credit_score: int,
    late_payments: int,
    age: int,
    employment_years: float,
    guarantee_ratio: float,
    annual_interest_rate: float,
) -> RiskResult:
    reasons = []
    score = 100

    monthly_income = annual_income / 12 if annual_income > 0 else 0
    pay = monthly_payment(loan_amount, annual_interest_rate, loan_years)
    total_monthly_debt = pay + existing_debt + monthly_expense
    debt_ratio = total_monthly_debt / monthly_income if monthly_income > 0 else 1

    if debt_ratio <= 0.35:
        reasons.append("债务收入比优秀，偿债压力较低。")
    elif debt_ratio <= 0.5:
        score -= 12
        reasons.append("债务收入比较高，需要关注现金流稳定性。")
    elif debt_ratio <= 0.65:
        score -= 25
        reasons.append("债务收入比偏高，存在明显偿债压力。")
    else:
        score -= 40
        reasons.append("债务收入比过高，违约风险较大。")

    if credit_score >= 780:
        reasons.append("信用评分优秀，历史信用表现良好。")
    elif credit_score >= 700:
        score -= 5
        reasons.append("信用评分良好，整体风险可控。")
    elif credit_score >= 650:
        score -= 15
        reasons.append("信用评分一般，建议提高信用记录质量。")
    else:
        score -= 30
        reasons.append("信用评分较低，信用风险偏高。")

    if late_payments == 0:
        reasons.append("无逾期记录，履约习惯较好。")
    elif late_payments <= 2:
        score -= 10
        reasons.append("存在少量逾期记录，需要持续观察。")
    elif late_payments <= 5:
        score -= 22
        reasons.append("逾期记录偏多，会显著影响审批。")
    else:
        score -= 35
        reasons.append("逾期记录严重，违约概率较高。")

    if employment_years >= 5:
        reasons.append("工作年限较长，收入稳定性较强。")
    elif employment_years >= 2:
        score -= 5
        reasons.append("工作稳定性尚可。")
    else:
        score -= 15
        reasons.append("工作年限较短，收入连续性存在不确定性。")

    if guarantee_ratio >= 0.35:
        reasons.append("担保/缓冲比例较高，有助于提升审批通过率。")
    elif guarantee_ratio >= 0.2:
        score -= 6
        reasons.append("担保/缓冲比例正常，但抗风险缓冲一般。")
    else:
        score -= 18
        reasons.append("担保/缓冲比例偏低，审批压力较大。")

    if 25 <= age <= 50:
        reasons.append("年龄处于较优借贷区间。")
    elif 21 <= age < 25 or 50 < age <= 60:
        score -= 6
        reasons.append("年龄因素中性，对结果有轻微影响。")
    else:
        score -= 12
        reasons.append("年龄维度存在一定审慎因素。")

    income_multiple = loan_amount / annual_income if annual_income > 0 else 99
    if income_multiple <= 3:
        reasons.append("贷款金额与收入匹配度较好。")
    elif income_multiple <= 6:
        score -= 8
        reasons.append("贷款规模较大，但仍有评估空间。")
    else:
        score -= 20
        reasons.append("贷款金额相对收入偏高，杠杆水平较高。")

    score = max(0, min(100, round(score)))

    if score >= 85:
        level = "A（低风险）"
        decision = "建议通过"
        lending_eligibility = "可以放贷"
    elif score >= 70:
        level = "B（较低风险）"
        decision = "谨慎通过"
        lending_eligibility = "大概率可以放贷"
    elif score >= 55:
        level = "C（中等风险）"
        decision = "建议补充材料后复审"
        lending_eligibility = "有条件放贷"
    elif score >= 40:
        level = "D（较高风险）"
        decision = "不建议直接通过"
        lending_eligibility = "放贷难度较高"
    else:
        level = "E（高风险）"
        decision = "建议拒绝"
        lending_eligibility = "不建议放贷"

    return RiskResult(
        score=score,
        level=level,
        decision=decision,
        lending_eligibility=lending_eligibility,
        monthly_payment=pay,
        debt_ratio=debt_ratio,
        explanation=reasons,
    )


# =========================
# 数据存储
# =========================
def save_record(record: Dict):
    df_new = pd.DataFrame([record])
    if os.path.exists(DATA_FILE):
        df_old = pd.read_csv(DATA_FILE)
        df = pd.concat([df_old, df_new], ignore_index=True)
    else:
        df = df_new
    df.to_csv(DATA_FILE, index=False, encoding="utf-8-sig")


def load_records() -> pd.DataFrame:
    if os.path.exists(DATA_FILE):
        return pd.read_csv(DATA_FILE)
    return pd.DataFrame()


# =========================
# PDF 字体处理
# =========================
def try_register_font(font_name: str, font_path: str) -> bool:
    try:
        if os.path.exists(font_path):
            pdfmetrics.registerFont(TTFont(font_name, font_path))
            return True
    except Exception:
        return False
    return False


def get_chinese_font_name() -> Optional[str]:
    """
    按优先级寻找可用中文字体：
    1. Windows 系统字体
    2. 项目目录 fonts 下字体
    """
    if not PDF_AVAILABLE:
        return None

    font_candidates = [
        ("SimHei", r"C:\Windows\Fonts\simhei.ttf"),
        ("MicrosoftYaHei", r"C:\Windows\Fonts\msyh.ttc"),
        ("MicrosoftYaHeiUI", r"C:\Windows\Fonts\msyhbd.ttc"),
        ("SimSun", r"C:\Windows\Fonts\simsun.ttc"),
        ("NotoSansSC", os.path.join("fonts", "NotoSansSC-Regular.ttf")),
        ("SimHeiLocal", os.path.join("fonts", "SimHei.ttf")),
        ("MSYHLocal", os.path.join("fonts", "msyh.ttc")),
    ]

    for font_name, font_path in font_candidates:
        if try_register_font(font_name, font_path):
            return font_name

    return None


# =========================
# PDF 导出
# =========================
def build_pdf_report(applicant_name: str, payload: Dict, result: RiskResult) -> BytesIO:
    if not PDF_AVAILABLE:
        raise RuntimeError("未安装 reportlab，请先执行：pip install reportlab")

    font_name = get_chinese_font_name()
    if font_name is None:
        raise RuntimeError(
            "无法加载中文字体。请确认系统存在中文字体，或在项目目录下放置 fonts/SimHei.ttf / fonts/NotoSansSC-Regular.ttf"
        )

    buffer = BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
    )

    styles = getSampleStyleSheet()
    styles["Title"].fontName = font_name
    styles["Heading1"].fontName = font_name
    styles["Heading2"].fontName = font_name
    styles["Heading3"].fontName = font_name
    styles["Normal"].fontName = font_name
    styles["Italic"].fontName = font_name

    styles["Title"].fontSize = 18
    styles["Heading2"].fontSize = 13
    styles["Normal"].fontSize = 10
    styles["Italic"].fontSize = 9

    story = []

    title = Paragraph("风险评估报告", styles["Title"])
    subtitle = Paragraph(
        f"申请人：{applicant_name}　　生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        styles["Normal"],
    )
    story.extend([title, Spacer(1, 8), subtitle, Spacer(1, 12)])

    info_data = [["字段", "数值"]]
    for k, v in payload.items():
        info_data.append([str(k), str(v)])

    info_table = Table(info_data, colWidths=[60 * mm, 110 * mm])
    info_table.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), font_name),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#173b8f")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("BACKGROUND", (0, 1), (-1, -1), colors.whitesmoke),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("ALIGN", (0, 0), (-1, -1), "LEFT"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.extend([
        Paragraph("一、输入信息摘要", styles["Heading2"]),
        Spacer(1, 4),
        info_table,
        Spacer(1, 12),
    ])

    result_data = [
        ["风险评分", str(result.score)],
        ["风险等级", result.level],
        ["审批建议", result.decision],
        ["是否放贷", result.lending_eligibility],
        ["预计月供", f"{result.monthly_payment:,.2f} 元"],
        ["债务收入比", f"{result.debt_ratio:.2%}"],
    ]

    result_table = Table([["结果项", "结果值"]] + result_data, colWidths=[60 * mm, 110 * mm])
    result_table.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), font_name),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#3c78ff")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("BACKGROUND", (0, 1), (-1, -1), colors.beige),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("ALIGN", (0, 0), (-1, -1), "LEFT"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.extend([
        Paragraph("二、评估结果", styles["Heading2"]),
        Spacer(1, 4),
        result_table,
        Spacer(1, 12),
    ])

    story.append(Paragraph("三、风险说明", styles["Heading2"]))
    story.append(Spacer(1, 4))
    for idx, item in enumerate(result.explanation, start=1):
        story.append(Paragraph(f"{idx}. {item}", styles["Normal"]))
        story.append(Spacer(1, 4))

    story.append(Spacer(1, 10))
    story.append(
        Paragraph(
            "免责声明：本报告仅用于演示与学习，不构成真实授信或放贷审批意见。",
            styles["Italic"],
        )
    )

    doc.build(story)
    buffer.seek(0)
    return buffer


# =========================
# 登录页
# =========================
def render_login_page():
    st.markdown(
        f"""
        <div class="hero-card">
            <h1 style="margin-bottom: 0.3rem;">🔐 {APP_TITLE}</h1>
            <p style="margin: 0; opacity: 0.95;">支持 CKKS 同态加密、管理员后台和 PDF 报告导出</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns([1, 1.2, 1])
    with c2:
        st.markdown('<div class="login-card">', unsafe_allow_html=True)
        st.subheader("登录系统")
        username = st.text_input("用户名")
        password = st.text_input("密码", type="password")
        login_btn = st.button("登录", use_container_width=True)
        st.caption("演示账号：user / 123456 ｜ admin / admin123")
        st.markdown("</div>", unsafe_allow_html=True)

        if login_btn:
            if login(username, password):
                st.success("登录成功")
                st.rerun()
            else:
                st.error("用户名或密码错误")


# =========================
# 主业务页
# =========================
def render_app_page():
    st.markdown(
        f"""
        <div class="hero-card">
            <h1 style="margin-bottom: 0.35rem;">📊 {APP_TITLE}</h1>
            <p style="font-size: 1rem; margin-bottom: 0; opacity: 0.95;">
                当前登录：{st.session_state.display_name}（{st.session_state.role}）
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    top1, top2, top3 = st.columns([1, 1, 1])
    with top1:
        st.info("手机端可直接通过浏览器访问部署后的公网链接。")
    with top2:
        if st.session_state.role == "admin":
            st.success("管理员后台已启用")
    with top3:
        if st.button("退出登录", use_container_width=True):
            logout()
            st.rerun()

    tab_titles = ["风险评估", "PDF 报告导出"]
    if st.session_state.role == "admin":
        tab_titles.append("管理员后台")
    tabs = st.tabs(tab_titles)

    # -------------------------
    # 风险评估
    # -------------------------
    with tabs[0]:
        left, right = st.columns([1.15, 0.85], gap="large")

        with left:
            st.subheader("🧾 基础资料输入")
            applicant_name = st.text_input("申请人姓名", value="张三")
            privacy_mode = st.toggle("启用 CKKS 同态加密模式", value=False)

            if privacy_mode and not CKKS_AVAILABLE:
                st.warning("当前环境未安装 TenSEAL，无法启用 CKKS。请先安装：pip install tenseal")
                privacy_mode = False
            elif privacy_mode:
                st.success("已启用 CKKS 模式：敏感数值会先加密，再进行部分密文评分计算。")

            c1, c2 = st.columns(2)
            with c1:
                loan_amount = st.number_input("信贷金额（元）", min_value=10000, max_value=50000000, value=800000, step=10000)
                loan_years = st.slider("借款期限（年）", min_value=1, max_value=30, value=20)
                annual_income = st.number_input("年收入（元）", min_value=10000, max_value=5000000, value=300000, step=10000)
                age = st.slider("年龄", min_value=18, max_value=75, value=32)
                employment_years = st.slider("工作年限", min_value=0.0, max_value=40.0, value=4.0, step=0.5)

            with c2:
                monthly_expense = st.number_input("每月固定支出（元）", min_value=0, max_value=200000, value=12000, step=500)
                existing_debt = st.number_input("现有每月负债（元）", min_value=0, max_value=200000, value=3000, step=500)
                credit_score = st.slider("信用评分", min_value=300, max_value=850, value=720)
                late_payments = st.slider("历史逾期次数", min_value=0, max_value=20, value=1)
                guarantee_ratio = st.slider("担保/缓冲比例", min_value=0.0, max_value=1.0, value=0.30, step=0.01)

            annual_interest_rate_percent = st.slider("年化利率（%）", min_value=1.0, max_value=15.0, value=4.2, step=0.1)
            annual_interest_rate = annual_interest_rate_percent / 100

            run = st.button("开始评估", use_container_width=True)

        with right:
            st.subheader("📌 评估说明")
            st.markdown(
                """
                <div class="metric-card">
                    <p><b>系统能力</b></p>
                    <p class="small-note">支持风险评分、风险等级、审批建议、是否放贷判断。</p>
                    <p class="small-note">支持 CKKS 同态加密演示模式，降低敏感数据明文暴露风险。</p>
                    <p class="small-note">支持管理员后台查看历史记录，并支持 PDF 报告导出。</p>
                    <p class="small-note">本系统适合作为课程设计、毕设演示、业务原型，不可直接替代真实金融机构生产系统。</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        if run:
            plaintext_result = calculate_risk(
                loan_amount=loan_amount,
                loan_years=loan_years,
                annual_income=annual_income,
                monthly_expense=monthly_expense,
                existing_debt=existing_debt,
                credit_score=credit_score,
                late_payments=late_payments,
                age=age,
                employment_years=employment_years,
                guarantee_ratio=guarantee_ratio,
                annual_interest_rate=annual_interest_rate,
            )

            result = plaintext_result
            encrypted_score = None

            if privacy_mode and CKKS_AVAILABLE:
                ckks_context = create_ckks_context()
                sensitive_payload = {
                    "loan_amount": loan_amount,
                    "annual_income": annual_income,
                    "monthly_expense": monthly_expense,
                    "existing_debt": existing_debt,
                    "credit_score": credit_score,
                }
                _ = encrypt_sensitive_profile(ckks_context, sensitive_payload)

                income_multiple = loan_amount / annual_income if annual_income > 0 else 99
                normalized = build_normalized_features(
                    debt_ratio=plaintext_result.debt_ratio,
                    credit_score=credit_score,
                    late_payments=late_payments,
                    employment_years=employment_years,
                    guarantee_ratio=guarantee_ratio,
                    income_multiple=income_multiple,
                    age=age,
                )
                encrypted_score = encrypted_linear_risk_score(ckks_context, normalized)

            st.session_state.latest_payload = {
                "applicant_name": applicant_name,
                "loan_amount": loan_amount,
                "loan_years": loan_years,
                "annual_income": annual_income,
                "monthly_expense": monthly_expense,
                "existing_debt": existing_debt,
                "credit_score": credit_score,
                "late_payments": late_payments,
                "age": age,
                "employment_years": employment_years,
                "guarantee_ratio": guarantee_ratio,
                "annual_interest_rate": annual_interest_rate_percent,
                "privacy_mode": privacy_mode,
            }
            st.session_state.latest_result = result
            st.session_state.latest_encrypted_score = encrypted_score

            record = {
                "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "operator": st.session_state.username,
                "applicant_name": applicant_name,
                "loan_amount": loan_amount,
                "annual_income": annual_income,
                "credit_score": credit_score,
                "risk_score": result.score,
                "risk_level": result.level,
                "decision": result.decision,
                "lending_eligibility": result.lending_eligibility,
                "debt_ratio": round(result.debt_ratio, 4),
                "monthly_payment": round(result.monthly_payment, 2),
                "privacy_mode": privacy_mode,
                "encrypted_score": encrypted_score if encrypted_score is not None else "",
            }
            save_record(record)

        if st.session_state.latest_result is not None:
            result = st.session_state.latest_result
            encrypted_score = st.session_state.latest_encrypted_score
            payload = st.session_state.latest_payload

            st.markdown("---")
            st.subheader("📈 风险评估结果")

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("风险评分", f"{result.score} / 100")
            m2.metric("风险等级", result.level)
            m3.metric("审批建议", result.decision)
            m4.metric("是否放贷", result.lending_eligibility)

            extra1, extra2 = st.columns(2)
            extra1.metric("预计月供", f"¥ {result.monthly_payment:,.0f}")
            extra2.metric("债务收入比", f"{result.debt_ratio:.1%}")

            if encrypted_score is not None:
                s1, s2 = st.columns(2)
                s1.metric("CKKS 密文评分", f"{encrypted_score} / 100")
                s2.metric("隐私计算状态", "已启用")

            if result.score >= 70:
                box_class = "result-good"
            elif result.score >= 50:
                box_class = "result-mid"
            else:
                box_class = "result-bad"

            st.markdown(
                f"""
                <div class="{box_class}">
                    系统结论：{result.decision} ｜ 风险等级：{result.level} ｜ 是否放贷：{result.lending_eligibility}
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown("### 🧠 评估依据")
            for idx, item in enumerate(result.explanation, start=1):
                st.write(f"{idx}. {item}")

            radar_df = pd.DataFrame(
                {
                    "维度": ["信用表现", "还款能力", "工作稳定", "担保水平", "年龄区间", "杠杆控制"],
                    "得分": [
                        min(100, max(30, payload["credit_score"] / 8.5 * 100)),
                        max(20, 100 - result.debt_ratio * 100),
                        min(100, 40 + payload["employment_years"] * 12),
                        min(100, payload["guarantee_ratio"] * 250),
                        90 if 25 <= payload["age"] <= 50 else 65,
                        max(20, 100 - (payload["loan_amount"] / max(payload["annual_income"], 1)) * 12),
                    ],
                }
            )
            fig = px.line_polar(radar_df, r="得分", theta="维度", line_close=True)
            fig.update_traces(fill="toself")
            fig.update_layout(height=420, margin=dict(l=20, r=20, t=30, b=20))
            st.plotly_chart(fig, use_container_width=True)

    # -------------------------
    # PDF 导出
    # -------------------------
    with tabs[1]:
        st.subheader("📄 导出风险评估 PDF")

        if st.session_state.latest_result is None:
            st.info("请先在“风险评估”页完成一次评估，系统才会生成可导出的 PDF 报告。")
        else:
            payload = st.session_state.latest_payload
            result = st.session_state.latest_result

            preview_df = pd.DataFrame([
                {"字段": "申请人", "值": payload["applicant_name"]},
                {"字段": "风险评分", "值": result.score},
                {"字段": "风险等级", "值": result.level},
                {"字段": "审批建议", "值": result.decision},
                {"字段": "是否放贷", "值": result.lending_eligibility},
            ])
            st.dataframe(preview_df, use_container_width=True, hide_index=True)

            if not PDF_AVAILABLE:
                st.warning("当前环境未安装 reportlab，无法导出 PDF。请先安装：pip install reportlab")
            else:
                try:
                    pdf_payload = dict(payload)
                    pdf_payload["risk_score"] = result.score
                    pdf_payload["risk_level"] = result.level
                    pdf_payload["decision"] = result.decision
                    pdf_payload["lending_eligibility"] = result.lending_eligibility

                    pdf_buffer = build_pdf_report(payload["applicant_name"], pdf_payload, result)

                    st.download_button(
                        label="下载 PDF 报告",
                        data=pdf_buffer,
                        file_name=f"risk_report_{payload['applicant_name']}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                        mime="application/pdf",
                        use_container_width=True,
                    )
                except Exception as e:
                    st.error(f"PDF 生成失败：{e}")

    # -------------------------
    # 管理员后台
    # -------------------------
    if st.session_state.role == "admin":
        with tabs[2]:
            st.subheader("🛠 管理员后台")
            df = load_records()
            if df.empty:
                st.info("暂无评估记录。")
            else:
                k1, k2, k3 = st.columns(3)
                k1.metric("总记录数", len(df))
                k2.metric("平均评分", f"{df['risk_score'].mean():.1f}")
                approve_rate = (df["lending_eligibility"].astype(str).str.contains("放贷")).mean() * 100
                k3.metric("放贷相关比例", f"{approve_rate:.1f}%")

                st.markdown("### 历史评估记录")
                st.dataframe(df, use_container_width=True, hide_index=True)

                st.markdown("### 风险等级分布")
                level_counts = df["risk_level"].value_counts().reset_index()
                level_counts.columns = ["风险等级", "数量"]
                fig_bar = px.bar(level_counts, x="风险等级", y="数量", text="数量", height=360)
                fig_bar.update_layout(margin=dict(l=20, r=20, t=30, b=20))
                st.plotly_chart(fig_bar, use_container_width=True)

                csv_bytes = df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
                st.download_button(
                    label="导出后台记录 CSV",
                    data=csv_bytes,
                    file_name=f"risk_records_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

    st.markdown("---")
    st.caption(
        "免责声明：本页面仅用于演示与学习。CKKS 同态加密可以降低敏感数据在计算过程中的明文暴露风险，但不能单独保证绝对安全。"
        "生产环境仍需结合 HTTPS、密钥管理、访问控制、审计、最小化日志与安全隔离。"
    )


# =========================
# 入口
# =========================
init_session()

if not st.session_state.authenticated:
    render_login_page()
else:
    render_app_page()
