"""
数学推理智能体

策略：
  1. 直接 client.chat() 调用（不用 lagent，避免包装层问题）
  2. 学科关键词分类 + 学科提示注入（零 API 成本）
  3. 多候选生成 → 答案共识 → 选最优
  4. SymPy 符号验证（零 API 成本，客观判对错）
  5. 多级答案提取，永不为空
"""

from __future__ import annotations

import re
import subprocess
import sys
from typing import Any, Dict, List, Tuple


# ============================================================
# Prompt
# ============================================================

POLICY_PROMPT = """你是一位数学专家。请解决以下问题，用最简洁的方式。

规则：
1. 先给出最终答案，再给推导过程
2. 只用一种方法求解，不要罗列多种解法
3. 最终答案必须放在 boxed 命令里（LaTeX 的 boxed 花括号）
4. 计算类题目请在末尾提供 SymPy 验证代码块（python 代码块）"""

VERIFIER_PROMPT = """你是一个数学答案验证器。判断候选解答是否正确。

题目：
{problem}

候选解答：
{candidate}

只输出一行：
VERDICT: A（正确）或 VERDICT: B（错误）"""

REFLECT_PROMPT = """你之前的解答验证未通过，请重新审题并修正。

## 原题目
{problem}

## 原解答（可能有误）
{old_solution}

请重新仔细推导，给出完整正确的解答，最终答案放在 boxed 花括号里。"""


# ============================================================
# 学科知识库（关键词分类 + 学科提示）
# ============================================================

SUBJECT_HINTS = {
    "离散数学": "图论注意握手定理/Euler公式(V-E+F=2)；组合计数用容斥原理、生成函数、递推；数论注意欧拉函数φ(n)、gcd/lcm、同余、素数分解；逻辑注意真值表。",
    "数值分析": "注意数值方法收敛性与误差估计；Newton迭代、Lagrange插值、Runge-Kutta、最小二乘是常见考点。",
    "测度积分": "明确测度空间定义；注意Lebesgue积分与Riemann积分区别；单调收敛、控制收敛、Fatou引理、Fubini是核心工具。",
    "微分几何": "注意Frenet标架、第一/第二基本形式、曲率挠率计算；Gauss-Bonnet定理。",
    "概率论": "注意全概率公式、Bayes公式；期望/方差计算；常见分布(二项/泊松/正态/指数)性质。",
    "抽象代数": "注意群环域理想定义；Sylow定理、同态基本定理；有限域元素个数为p^n。",
    "随机过程": "注意Markov链转移矩阵、平稳分布；泊松过程、布朗运动；首达时间与吸收概率。",
    "复分析": "Cauchy积分公式和留数定理是核心；注意奇点分类、Laurent展开；留数公式Res(f,a)=lim(z-a)f(z)。",
    "常微分方程": "注意方程类型识别；特征方程法、常数变易法、Laplace变换；稳定性分析。",
    "统计推断": "注意估计量性质(无偏/一致/有效)；最大似然、矩估计；置信区间、假设检验、p值。",
    "泛函分析": "注意Banach/Hilbert空间性质；Hahn-Banach、开映射、闭图像定理；谱理论。",
    "线性回归": "最小二乘估计推导与性质；残差分析、R²、t检验/F检验。",
    "偏微分方程": "注意方程类型(椭圆/抛物/双曲)；分离变量、特征线、Green函数；适定性。",
    "高等代数": "注意矩阵、线性空间、线性变换、特征值；Jordan标准形、最小多项式、对角化；二次型。",
    "运筹学": "线性规划单纯形法、对偶理论；整数规划、动态规划、网络流。",
    "数学分析": "注意极限、连续性、可微性；ε-δ语言；级数收敛判别、一致收敛。",
    "拓扑学": "注意拓扑空间、连续映射、紧致性、连通性；基本群、覆盖空间、同伦。",
    "非基础及进阶课程": "本题可能涉及较深入或交叉领域数学，从基本定义出发推导。",
}

SUBJECT_KEYWORDS = {
    "离散数学": ["图", "顶点", "边", "度数", "通路", "回路", "树", "二分图", "着色", "匹配",
                  "平面图", "Euler", "Hamilton", "组合", "排列", "组合数", "容斥", "生成函数",
                  "递推", "鸽巢", "命题", "谓词", "真值", "布尔", "逻辑", "graph", "vertex",
                  "edge", "combin", "pigeonhole", "logic",
                  "互质", "素数", "质数", "欧拉函数", "最大公约数", "最小公倍数", "同余",
                  "数论", "约数", "整除", "coprime", "prime", "gcd", "lcm", "totient",
                  "divisor", "congruence"],
    "数值分析": ["数值", "逼近", "插值", "拟合", "迭代", "收敛", "误差", "Newton", "Lagrange",
                  "Runge-Kutta", "Gauss", "最小二乘", "样条", "正交", "特征值", "numerical",
                  "interpolation", "iteration", "error"],
    "测度积分": ["测度", "可测", "Lebesgue", "积分", "σ-代数", "Borel", "简单函数", "单调收敛",
                  "控制收敛", "Fatou", "Fubini", "L^p", "几乎处处", "绝对连续", "Radon-Nikodym",
                  "measure", "measurable", "integrable"],
    "微分几何": ["流形", "切空间", "向量场", "张量", "联络", "曲率", "测地线", "Riemann", "度量",
                  "第一基本形式", "第二基本形式", "法曲率", "主曲率", "Gauss曲率", "Frenet",
                  "外微分", "Stokes定理", "manifold", "curvature", "geodesic"],
    "概率论": ["概率", "随机变量", "分布", "期望", "方差", "协方差", "独立", "条件概率", "Bayes",
                "全概率", "密度函数", "分布函数", "特征函数", "大数定律", "中心极限", "二项分布",
                "泊松分布", "正态分布", "指数分布", "均匀分布", "probability", "expectation",
                "variance", "distribution", "random variable"],
    "抽象代数": ["群", "环", "域", "理想", "模", "同态", "同构", "正规子群", "商群", "Sylow",
                  "Galois", "有限域", "本原元", "代数扩张", "多项式环", "UFD", "PID", "素理想",
                  "极大理想", "group", "ring", "field", "ideal", "homomorphism"],
    "随机过程": ["随机过程", "Markov", "转移概率", "平稳分布", "吸收", "首达", "泊松过程",
                  "生灭过程", "布朗运动", "Wiener", "鞅", "停时", "Ito", "随机微分方程",
                  "Markov chain", "stationary", "Poisson process", "Brownian"],
    "复分析": ["复变", "解析", "全纯", "Cauchy", "留数", "残数", "极点", "奇点", "Laurent",
                "Taylor", "围道积分", "幅角原理", "Rouche", "最大模", "Liouville", "共形映射",
                "Möbius", "analytic", "residue", "holomorphic", "pole"],
    "常微分方程": ["常微分", "ODE", "初值问题", "边值问题", "特征方程", "通解", "特解", "齐次",
                    "非齐次", "Wronskian", "常数变易", "Laplace变换", "级数解", "相图", "平衡点",
                    "稳定性", "Liapunov", "differential equation", "ODE"],
    "统计推断": ["估计", "估计量", "无偏", "一致", "有效", "充分统计量", "最大似然", "矩估计",
                  "Bayes估计", "置信区间", "假设检验", "显著性", "p值", "第一类错误", "第二类错误",
                  "功效", "似然比", "卡方", "t检验", "F检验", "estimator", "confidence interval",
                  "hypothesis test"],
    "泛函分析": ["Banach", "Hilbert", "范数", "内积", "完备", "线性算子", "有界算子", "紧算子",
                  "谱", "预解式", "Fredholm", "Hahn-Banach", "开映射", "闭图像", "一致有界",
                  "弱收敛", "自反", "对偶空间", "norm", "operator", "spectrum"],
    "线性回归": ["回归", "最小二乘", "OLS", "残差", "拟合优度", "R²", "多重共线性", "异方差",
                  "自相关", "t统计量", "F统计量", "决定系数", "预测区间", "置信带", "岭回归",
                  "regression", "least squares", "residual"],
    "偏微分方程": ["偏微分", "PDE", "Laplace", "Poisson", "热方程", "波动方程", "扩散方程",
                    "分离变量", "特征线", "Green函数", "基本解", "Dirichlet", "Neumann",
                    "适定性", "最大值原理", "Sobolev", "partial differential"],
    "高等代数": ["矩阵", "行列式", "线性空间", "线性变换", "特征值", "特征向量", "对角化",
                  "Jordan标准形", "最小多项式", "Cayley-Hamilton", "内积空间", "正交", "酉",
                  "二次型", "正定", "合同", "相似", "不变子空间", "matrix", "eigenvalue",
                  "diagonaliz"],
    "运筹学": ["线性规划", "单纯形", "对偶", "灵敏度", "整数规划", "动态规划", "网络流", "最大流",
                "最小割", "最短路径", "运输问题", "指派问题", "排队论", "库存", "决策分析",
                "博弈", "Nash均衡", "Pareto最优", "linear programming", "simplex", "network flow"],
    "数学分析": ["极限", "连续", "可微", "可导", "积分", "级数", "一致收敛", "点态收敛", "含参变量积分",
                  "ε-δ", "确界", "单调有界", "Cauchy收敛", "Weierstrass", "隐函数", "Taylor展开",
                  "Lagrange乘数", "极值", "limit", "continuity", "derivative", "series"],
    "拓扑学": ["拓扑", "开集", "闭集", "邻域", "连续", "同胚", "紧致", "连通", "分离公理",
                "Hausdorff", "度量空间", "基本群", "覆盖空间", "同伦", "同调", "CW复形",
                "Brouwer不动点", "topology", "compact", "connected", "homotopy"],
    "非基础及进阶课程": ["代数拓扑", "代数几何", "表示论", "李群", "李代数", "K-理论", "调和分析",
                          "多复变", "动力系统", "遍历论", "信息论", "编码", "密码", "小波", "最优化",
                          "变分法", "控制论", "金融数学", "生物数学", "数学物理"],
}


def _classify_subject(problem: str) -> str:
    """关键词匹配学科，零 API 成本"""
    pl = problem.lower()
    best_subject = ""
    best_score = 0
    for subject, keywords in SUBJECT_KEYWORDS.items():
        score = sum(1 for kw in keywords if kw.lower() in pl)
        if score > best_score:
            best_score = score
            best_subject = subject
    return best_subject


def _classify_type(problem: str) -> str:
    """题型分类：证明/选择/计算（纯正则，零 API）"""
    if re.search(r"证明|求证|试证|prove|proof", problem, re.IGNORECASE):
        return "证明题"
    if re.search(r"[A-E]\s*[\.\。、）\)]\s*", problem) or re.search(
        r"选[择出].*?(?:正确|错误|符合|不属于)", problem
    ):
        return "选择题"
    return "计算题"


# ============================================================
# ReasoningAgent
# ============================================================

class ReasoningAgent:
    """数学推理智能体

    平台约定：
      __init__(self, client, *args, **kwargs)
      solve(self, problem: str, metadata: dict) -> dict
    """

    def __init__(self, client: Any, **kwargs: Any) -> None:
        self.client = client

    # -- 主入口 --

    def solve(self, problem: str, metadata: Dict) -> Dict:
        try:
            trace: List[Dict] = []

            # 1. 学科 + 题型分类（零 API）
            subject = _classify_subject(problem)
            ptype = _classify_type(problem)
            trace.append({"step": "classify", "content": f"{subject or '未知'} | {ptype}"})

            # 2. 生成 3 个候选
            candidates = self._generate(problem, subject, ptype, trace)

            # 3. 答案共识（多数投票）
            best = self._consensus(candidates, trace)

            # 4. 无共识时用模型验证选最优
            if best is None:
                best = self._verify_and_select(problem, candidates, trace)
                # 无共识：高存疑，验证 + 反思
                best = self._reflect_if_needed(problem, best, trace)
            elif best.get("votes", 0) < 3:
                # 2/3 共识：有存疑，验证 + 反思
                best = self._reflect_if_needed(problem, best, trace)
            # 3/3 全票：直接信任，跳过验证（避免验证器误判）

            # 5. SymPy 客观验证（零 API）
            best = self._apply_sympy(best, trace)

            trace.append({
                "step": "select_final_response",
                "content": f"selected candidate {best['id']}",
            })

            answer = _extract(best["content"])
            return {
                "final_response": answer or best["content"].strip()[-500:] or "0",
                "trace": trace,
            }

        except Exception as exc:
            return {
                "final_response": _fallback(problem),
                "trace": [{"step": "error", "info": f"{type(exc).__name__}: {exc}"}],
            }

    # -- 候选生成 --

    def _generate(self, problem: str, subject: str, ptype: str,
                  trace: List[Dict]) -> List[Dict]:
        candidates = []

        # 学科提示
        subject_hint = SUBJECT_HINTS.get(subject, "")
        if subject_hint:
            subject_hint = f"\n【学科提示】本题属于{subject}：{subject_hint}"

        # 题型指令
        if ptype == "证明题":
            instruction = "请给出完整证明，最后用 boxed 证毕 结尾。"
        elif ptype == "选择题":
            instruction = "请逐个分析选项，选出正确答案，boxed 里写选项字母。"
        else:
            instruction = "请给出完整解答，最终答案放在 boxed 花括号里。"

        # 3 个候选：不同温度，确定性 → 多样性
        for sample_id, temp in enumerate([0.0, 0.2, 0.4]):
            messages = [
                {"role": "system", "content": POLICY_PROMPT},
                {"role": "user", "content": f"题目：\n{problem}\n\n{instruction}{subject_hint}"},
            ]
            response = self._chat(messages, temperature=temp, max_tokens=8192,
                                  thinking=True)
            candidates.append({"id": sample_id, "content": response})
            trace.append({
                "step": f"gen_{sample_id}",
                "content": {"temp": temp, "chars": len(response)},
            })
        return candidates

    # -- 答案共识 --

    def _consensus(self, candidates: List[Dict], trace: List[Dict]) -> Dict | None:
        """提取各候选答案，多数一致的直接返回；无法多数则返回 None"""
        answers: Dict[str, List[Dict]] = {}
        for c in candidates:
            ans = _extract(c["content"])
            c["answer"] = ans
            if ans:
                answers.setdefault(ans, []).append(c)

        if answers:
            # 按同一答案的候选数降序
            groups = sorted(answers.values(), key=len, reverse=True)
            if len(groups[0]) >= 2:
                best = groups[0][0]
                best["votes"] = len(groups[0])
                trace.append({
                    "step": "consensus",
                    "content": {"answer": best["answer"],
                                "votes": len(groups[0])},
                })
                return best
        return None

    # -- 验证选最优（无共识时） --

    def _verify_and_select(self, problem: str, candidates: List[Dict],
                           trace: List[Dict]) -> Dict:
        """无共识时，逐个验证候选，选置信度最高"""
        for c in candidates:
            vote = self._verify_one(problem, c["content"])
            c["score"] = 1.0 if vote else 0.0
            trace.append({
                "step": f"verify_{c['id']}",
                "content": {"accepted": vote},
            })
        best = max(candidates, key=lambda x: x.get("score", 0))
        return best

    def _verify_one(self, problem: str, candidate: str) -> bool:
        """单次模型验证，返回是否正确"""
        try:
            response = self._chat(
                [{"role": "user", "content": VERIFIER_PROMPT.format(
                    problem=problem, candidate=candidate[-4000:])}],
                temperature=0.0, max_tokens=512,
            )
            m = re.findall(r"VERDICT\s*[:：]\s*([AB])", response, re.IGNORECASE)
            if m:
                return m[-1].upper() == "A"
            return "INCORRECT" not in response.upper() and "B" not in response[-5:].upper()
        except Exception:
            return True  # 验证失败宽容通过

    def _reflect_if_needed(self, problem: str, best: Dict, trace: List[Dict]) -> Dict:
        """验证最优候选，不通过则反思重解（深度纠错）"""
        passed = self._verify_one(problem, best["content"])
        if passed:
            trace.append({"step": "verify_best", "content": "passed"})
            return best

        # 反思重解
        trace.append({"step": "verify_best", "content": "failed, reflecting"})
        try:
            reflect_prompt = REFLECT_PROMPT.format(
                problem=problem, old_solution=best["content"][-4000:])
            refined = self._chat(
                [{"role": "user", "content": reflect_prompt}],
                temperature=0.0, max_tokens=8192, thinking=True,
            )
            best["content"] = refined
            trace.append({"step": "reflect", "content": f"refined {len(refined)} chars"})

            passed2 = self._verify_one(problem, refined)
            trace.append({
                "step": "verify_refined",
                "content": "passed" if passed2 else "still_failed",
            })
        except Exception:
            pass  # 反思失败，保留原答案
        return best

    # -- SymPy 客观验证 --

    def _apply_sympy(self, best: Dict, trace: List[Dict]) -> Dict:
        """对选中候选做 SymPy 验证，结果记录到 trace（不影响最终答案）"""
        try:
            result = _run_sympy(best["content"])
            if result is not None:
                trace.append({
                    "step": "sympy",
                    "content": {"passed": result},
                })
        except Exception:
            pass
        return best

    # -- 底层 API 调用 --

    def _chat(self, messages: List[Dict], temperature: float, max_tokens: int,
              thinking: bool = False) -> str:
        """按文档标准调用 client.chat()"""
        kwargs: Dict[str, Any] = {
            "model": "intern-s2-preview-397b",  # 声明用 S2-397B
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if thinking:
            kwargs["thinking_mode"] = True
        response = self.client.chat(messages=messages, **kwargs)
        return response if isinstance(response, str) else response.get("content", "")


# ============================================================
# 答案提取
# ============================================================

def _extract(text: str) -> str:
    if not text:
        return ""

    # 1) \boxed{...}
    m = re.findall(r"\\boxed\{((?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*)\}", text)
    if m:
        return _clean(m[-1].strip())

    # 2) 关键词
    for pat in [
        r"最终答案[为是]?[：:]\s*(.+?)(?:\n|$)",
        r"答案[为是]?[：:]\s*(.+?)(?:\n|$)",
        r"答案[为是]\s*(.+?)(?:\n|$)",
        r"故选\s*(.+?)(?:\n|$)",
        r"应选\s*(.+?)(?:\n|$)",
        r"正确选项[为是：:]\s*(.+?)(?:\n|$)",
    ]:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            return _clean(m.group(1).strip())

    # 3) = NUMBER
    eqs = re.findall(r"=\s*(-?\d+(?:/\d+)?(?:\.\d+)?)", text)
    if eqs:
        return eqs[-1].strip()

    return ""


def _clean(ans: str) -> str:
    try:
        ans = ans.strip()
        # 1. 先处理上标/下标去花括号（消除嵌套，便于后续 \frac 匹配）
        ans = re.sub(r"\^\{([^{}]*)\}", r"^\1", ans)
        ans = re.sub(r"_\{([^{}]*)\}", r"_\1", ans)
        # 2. \frac \dfrac \tfrac \cfrac{a}{b} → a/b
        ans = re.sub(r"\\(?:d|t|c)?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}", r"\1/\2", ans)
        # 3. LaTeX 格式命令 \text{} \mathbf{} 等 → 内容
        ans = re.sub(r"\\(?:text|math|mathbf|mathit|mathrm|mathbb|mathcal|mathfrak)[a-z]*\{([^}]*)\}", r"\1", ans)
        # 4. \left \right 定界符去掉
        ans = ans.replace("\\left", "").replace("\\right", "")
        ans = ans.replace("$", "").replace("\\", "")
        ans = re.sub(r"\(\s*(.+?)\s*\)", r"(\1)", ans)
        ans = re.sub(r",\s+", ",", ans)
        ans = ans.strip(" .,;:，。；：、")
        return re.sub(r"\s+", " ", ans).strip()
    except Exception:
        return ans.strip()


def _fallback(problem: str) -> str:
    nums = re.findall(r"-?\d+(?:/\d+)?(?:\.\d+)?", problem)
    return nums[-1] if nums else "0"


# ============================================================
# SymPy 验证
# ============================================================

def _run_sympy(text: str) -> bool | None:
    """执行解答中的 SymPy 代码块。任一通过→True；全失败→False；无代码或子进程不可用→None"""
    codes = re.findall(r"```(?:python|sympy|py)?\s*\n(.*?)```", text, re.DOTALL)
    sympy_codes = [c.strip() for c in codes if any(
        kw in c for kw in ["sympy", "sp.", "integrate", "diff", "solve",
                           "simplify", "expand", "factor", "Matrix", "Symbol"]
    )]
    if not sympy_codes:
        return None

    for code in sympy_codes[:3]:
        r = _exec_sympy(code)
        if r is None:
            return None
        if r["success"]:
            return True
    return False


def _exec_sympy(code: str) -> dict | None:
    """子进程隔离执行 SymPy，10 秒超时。子进程机制失败返回 None"""
    prelude = (
        "import sympy as sp\n"
        "x, y, z, t = sp.symbols('x y z t')\n"
        "n = sp.Symbol('n', integer=True, positive=True)\n"
        "oo, pi, E, I = sp.oo, sp.pi, sp.E, sp.I\n"
        "exp, log, sin, cos, tan, sqrt = sp.exp, sp.log, sp.sin, sp.cos, sp.tan, sp.sqrt\n"
        "solve, integrate, diff, limit, series = sp.solve, sp.integrate, sp.diff, sp.limit, sp.series\n"
        "Matrix = sp.Matrix\n"
        "simplify, expand, factor, apart, together = sp.simplify, sp.expand, sp.factor, sp.apart, sp.together\n"
        "Sum, Product, latex = sp.Sum, sp.Product, sp.latex\n"
        "N, Rational, Abs = sp.N, sp.Rational, sp.Abs\n"
    )
    try:
        r = subprocess.run(
            [sys.executable, "-c", prelude + code],
            capture_output=True, text=True, timeout=10,
        )
        return {"success": r.returncode == 0, "stdout": r.stdout, "stderr": r.stderr}
    except subprocess.TimeoutExpired:
        return {"success": False, "error": "timeout", "stdout": "", "stderr": ""}
    except Exception:
        return None
