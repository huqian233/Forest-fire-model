# -*- coding: GB18030 -*-
"""
Forest Fire Model — 幂律/长@尾分布验证
========================================
一个元胞自动机模型:
  - 树木在 N×N 网格上生长, 成熟度遵循 S 曲线 (logistic)
  - 闪电随机点燃树木
  - 火灾以依赖树龄/大小的概率向邻居传播
  - 火灾面积分布应呈现幂律 (在 log-log 图上近似直线)

控制键:
  SPACE   暂停 / 继续
  
  R       重置模拟
  ↑ / ↓   加速 / 减速 (每帧模拟步数)
  G / g   增大 / 减小 树木萌生概率
  L / l   增大 / 减小 闪电概率
  B / b   增大 / 减小 火灾传播基础概率
  S       截图保存
  H       显示/隐藏帮助
"""

import numpy as np
import pygame
import sys
from collections import deque
import math
import os

# ─────────────────────── 可调参数 ───────────────────────

N = 300  # 网格尺寸 N×N
CELL_SIZE = 3  # 每个格子的像素大小
PANEL_WIDTH = 380  # 右侧面板宽度
FPS = 60  # 帧率上限
STEPS_PER_FRAME = 1  # 每帧模拟步数 (可用方向键调)

# 模型参数
P_GROWTH = 0.005  # 空格萌生树木的概率 (每步每格) — 较高以维持高密度森林
P_LIGHTNING = 0.000005  # 每步每棵树被闪电击中的概率 — 极低以让大树群积累
MAX_AGE = 500  # 用于颜色映射的最大年龄

# S 曲线参数 (logistic 成熟度)
S_K = 0.1  # 陡度 (平缓 → 中间树龄也有合理传播率, 利于连续幂律)
S_MID = 15  # 中点年龄 (更早半成熟, 增加中等规模火灾)

# 火灾传播
# 关键: spread_max 要足够高, 让老树区域能产生大火;
# spread_base 极低, 幼树充当防火带;
# 幂律来自年龄马赛克的自组织临界性, 而非渗流阈值本身.
SPREAD_BASE = 0.05  # 最小传播概率 (幼树也有一定传播率, 避免尺度断裂)
SPREAD_MAX = 0.85  # 最大传播概率 (老树高概率传播, 但非必燃)

# ─────────────────────── 颜色方案 ───────────────────────

COLOR_EMPTY = (18, 14, 10)
COLOR_BURNED = (45, 35, 25)
BG_COLOR = (22, 22, 28)
PANEL_BG = (28, 28, 34)
TEXT_COLOR = (210, 210, 215)
DIM_TEXT = (130, 130, 140)
ACCENT = (90, 190, 255)
ACCENT2 = (255, 180, 60)
GRID_LINE = (50, 50, 60)

# 树木颜色梯度 (从浅绿到深绿), 按成熟度 0→1
TREE_COLORS = [
	(140, 200, 80),  # 0.0 嫩芽
	(100, 180, 60),  # 0.2
	(60, 155, 45),  # 0.4
	(35, 130, 35),  # 0.6
	(20, 105, 25),  # 0.8
	(10, 80, 18),  # 1.0 古树
]

# 火焰颜色 (从黄到红到暗红)
FIRE_COLORS = [
	(255, 255, 100),  # 刚点燃 - 亮黄
	(255, 200, 50),
	(255, 140, 30),  # 橙
	(255, 80, 20),
	(220, 40, 15),  # 红
	(150, 25, 10),
	(80, 15, 8),  # 暗红 / 余烬
]

# ─────────────────────── 辅助函数 ───────────────────────


def lerp_color(c1, c2, t):
	"""线性插值两个颜色"""
	t = max(0.0, min(1.0, t))
	return (
		int(c1[0] + (c2[0] - c1[0]) * t),
		int(c1[1] + (c2[1] - c1[1]) * t),
		int(c1[2] + (c2[2] - c1[2]) * t),
	)


def color_from_gradient(colors, t):
	"""从颜色梯度列表中按 t ∈ [0,1] 取色"""
	t = max(0.0, min(1.0, t))
	n = len(colors) - 1
	idx = t * n
	lo = int(idx)
	hi = min(lo + 1, n)
	frac = idx - lo
	return lerp_color(colors[lo], colors[hi], frac)


def sigmoid(x):
	"""安全的 sigmoid"""
	x = np.clip(x, -500, 500)
	return 1.0 / (1.0 + np.exp(-x))


# ─────────────────────── 模型核心 ───────────────────────


class ForestFireModel:

	def __init__(self, n, params=None):
		self.n = n
		# 状态: 0 = 空地, >0 = 树龄, <0 = 正在燃烧 (负值=剩余燃烧步数)
		self.grid = np.zeros((n, n), dtype=np.float32)
		self.step_count = 0
		self.fire_sizes = []  # 历史火灾大小列表
		self.total_fires = 0
		self.last_fire_size = 0
		self.trees_count = 0
		self.burning_count = 0
		self.current_fires = []  # 当前燃烧中的坐标 (用于渲染)
		self.burn_timer = np.zeros((n, n), dtype=np.int32)  # 燃烧动画倒计时

		# 参数
		self.p_growth = P_GROWTH
		self.p_lightning = P_LIGHTNING
		self.s_k = S_K
		self.s_mid = S_MID
		self.spread_base = SPREAD_BASE
		self.spread_max = SPREAD_MAX

	def maturity(self, age):
		"""S 曲线成熟度, age → [0, 1]"""
		return 1.0 / (1.0 + math.exp(-self.s_k * (age - self.s_mid)))

	def maturity_array(self, ages):
		"""向量化的 S 曲线"""
		return sigmoid(self.s_k * (ages - self.s_mid))

	def spread_probability(self, age):
		"""火灾传播概率, 取决于目标树木成熟度"""
		m = self.maturity(age)
		return self.spread_base + (self.spread_max - self.spread_base) * m

	def ignite(self, r, c):
		"""从 (r,c) 点燃, BFS 传播, 返回火灾面积"""
		if self.grid[r, c] <= 0:
			return 0

		burned = []
		queue = deque()
		queue.append((r, c))
		visited = set()
		visited.add((r, c))

		while queue:
			cr, cc = queue.popleft()
			age = self.grid[cr, cc]
			if age <= 0:
				continue

			# 烧掉这棵树
			burned.append((cr, cc))
			self.grid[cr, cc] = 0
			self.burn_timer[cr, cc] = 8  # 燃烧动画持续帧数

			# 向四邻居传播
			for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
				nr, nc = cr + dr, cc + dc
				if 0 <= nr < self.n and 0 <= nc < self.n and (nr, nc) not in visited:
					visited.add((nr, nc))
					neighbor_age = self.grid[nr, nc]
					if neighbor_age > 0:
						prob = self.spread_probability(neighbor_age)
						if np.random.random() < prob:
							queue.append((nr, nc))

		return len(burned)

	def step(self):
		"""执行一步模拟"""
		n = self.n

		# 1. 所有树木长大一岁
		tree_mask = self.grid > 0
		self.grid[tree_mask] += 1

		# 2. 空地长出新树 (以概率 p_growth)
		empty_mask = self.grid == 0
		# 排除正在燃烧动画中的格子
		truly_empty = empty_mask & (self.burn_timer == 0)
		sprout = np.random.random((n, n)) < self.p_growth
		self.grid[truly_empty & sprout] = 1

		# 3. 闪电
		tree_mask = self.grid > 0
		tree_count = np.sum(tree_mask)
		self.trees_count = int(tree_count)

		if tree_count > 0:
			# 期望闪电次数
			expected = self.p_lightning * tree_count
			# 用泊松分布确定实际闪电数
			num_strikes = np.random.poisson(expected)
			num_strikes = min(num_strikes, 10)  # 限制最大值避免卡顿

			if num_strikes > 0:
				tree_coords = np.argwhere(tree_mask)
				if len(tree_coords) > 0:
					indices = np.random.choice(len(tree_coords), size=min(num_strikes, len(tree_coords)), replace=False)
					for idx in indices:
						r, c = tree_coords[idx]
						if self.grid[r, c] > 0:  # 可能已被前面的火烧掉
							fire_size = self.ignite(r, c)
							if fire_size > 0:
								self.fire_sizes.append(fire_size)
								self.total_fires += 1
								self.last_fire_size = fire_size

		# 4. 更新燃烧动画计时器
		burning_mask = self.burn_timer > 0
		self.burn_timer[burning_mask] -= 1
		self.burning_count = int(np.sum(burning_mask))

		self.step_count += 1

	def reset(self):
		"""重置模拟"""
		self.grid = np.zeros((self.n, self.n), dtype=np.float32)
		self.burn_timer = np.zeros((self.n, self.n), dtype=np.int32)
		self.step_count = 0
		self.fire_sizes = []
		self.total_fires = 0
		self.last_fire_size = 0
		self.trees_count = 0
		self.burning_count = 0

	def get_fire_histogram(self, num_bins=30):
		"""计算对数分箱的火灾大小频率分布 (PDF), 返回 (bin_centers, density)"""
		if len(self.fire_sizes) < 10:
			return None, None

		sizes = np.array(self.fire_sizes)
		sizes = sizes[sizes > 0]
		if len(sizes) < 10:
			return None, None

		log_min = 0
		log_max = np.log10(max(sizes) + 1)
		if log_max <= log_min:
			return None, None

		bin_edges = np.logspace(log_min, log_max, num_bins + 1)
		counts, _ = np.histogram(sizes, bins=bin_edges)
		# 归一化为概率密度: count / (total * bin_width)
		bin_widths = bin_edges[1:] - bin_edges[:-1]
		density = counts / (len(sizes) * bin_widths)

		bin_centers = np.sqrt(bin_edges[:-1] * bin_edges[1:])
		mask = density > 0
		return bin_centers[mask], density[mask]

	def get_fire_ccdf(self):
		"""计算互补累积分布函数 P(S >= s), 验证幂律的标准方法"""
		if len(self.fire_sizes) < 10:
			return None, None

		sizes = np.sort(self.fire_sizes)[::-1]  # 降序
		n = len(sizes)
		# CCDF: P(S >= s_i) = rank_i / n
		ccdf = np.arange(1, n + 1) / n

		# 去重并取每个唯一 size 的第一个出现 (最大的 CCDF 值)
		unique_sizes, first_idx = np.unique(sizes[::-1], return_index=True)
		# unique_sizes 是升序, 对应 ccdf 要反转
		ccdf_reversed = ccdf[::-1]
		unique_ccdf = ccdf_reversed[first_idx]

		mask = unique_sizes > 0
		return unique_sizes[mask], unique_ccdf[mask]


# ─────────────────────── 渲染器 ───────────────────────


class Renderer:

	def __init__(self, model):
		self.model = model
		self.grid_w = model.n * CELL_SIZE
		self.grid_h = model.n * CELL_SIZE
		self.width = self.grid_w + PANEL_WIDTH
		self.height = self.grid_h
		self.show_help = False

		pygame.init()
		self.screen = pygame.display.set_mode((self.width, self.height))
		pygame.display.set_caption("🌲 Forest Fire Model — 幂律分布验证")
		self.clock = pygame.time.Clock()

		# 用 surface 来高效渲染网格
		self.grid_surface = pygame.Surface((model.n, model.n))

		# 字体
		self.font_large = pygame.font.SysFont("consolas", 18, bold=True)
		self.font = pygame.font.SysFont("consolas", 14)
		self.font_small = pygame.font.SysFont("consolas", 12)

		# 预计算树木颜色查找表 (256 级) — numpy 数组便于向量化索引
		self.tree_color_lut = np.zeros((256, 3), dtype=np.uint8)
		for i in range(256):
			t = i / 255.0
			self.tree_color_lut[i] = color_from_gradient(TREE_COLORS, t)

		# 预计算火焰颜色查找表 (9 级, timer 0~8)
		self.fire_color_lut = np.zeros((9, 3), dtype=np.uint8)
		for i in range(9):
			t = i / 8.0  # 0 = 快熄灭, 1 = 刚点燃
			self.fire_color_lut[i] = color_from_gradient(FIRE_COLORS, 1.0 - t)

	def render_grid(self):
		"""将模型网格渲染到 grid_surface (全向量化, 无 Python 循环)"""
		model = self.model
		n = model.n

		# 用 numpy 批量计算颜色
		pixels = np.full((n, n, 3), COLOR_EMPTY, dtype=np.uint8)

		# 树木 — 用成熟度映射颜色 (向量化查表)
		tree_mask = model.grid > 0
		if np.any(tree_mask):
			ages = model.grid[tree_mask]
			maturity = model.maturity_array(ages)  # 0~1
			color_idx = np.clip((maturity * 255).astype(np.int32), 0, 255)
			pixels[tree_mask] = self.tree_color_lut[color_idx]

		# 燃烧中 (动画) — 向量化查表
		burn_mask = model.burn_timer > 0
		if np.any(burn_mask):
			timers = np.clip(model.burn_timer[burn_mask], 0, 8)
			pixels[burn_mask] = self.fire_color_lut[timers]

		# 余烬 / 刚烧完
		burned = (model.grid == 0) & (~burn_mask) & (model.burn_timer == 0)
		# burned 这里其实就是空地了, 已经被默认 COLOR_EMPTY 覆盖
		# 但为了区分"曾经有火"的区域, 我们给最近烧完但 timer 刚变 0 的不做特殊处理

		# 写入 surface
		pygame.surfarray.blit_array(self.grid_surface, pixels.transpose(1, 0, 2))

		# 缩放到显示大小
		scaled = pygame.transform.scale(self.grid_surface, (self.grid_w, self.grid_h))
		self.screen.blit(scaled, (0, 0))

	def render_panel(self, paused, steps_per_frame):
		"""渲染右侧信息面板"""
		model = self.model
		px = self.grid_w
		panel_rect = pygame.Rect(px, 0, PANEL_WIDTH, self.height)
		pygame.draw.rect(self.screen, PANEL_BG, panel_rect)
		pygame.draw.line(self.screen, GRID_LINE, (px, 0), (px, self.height), 2)

		x = px + 15
		y = 15

		# 标题
		title = self.font_large.render("Forest Fire Model", True, ACCENT)
		self.screen.blit(title, (x, y))
		y += 30

		# 状态
		state_text = "⏸ PAUSED" if paused else "▶ RUNNING"
		state_color = ACCENT2 if paused else (100, 255, 120)
		state = self.font.render(state_text, True, state_color)
		self.screen.blit(state, (x, y))
		y += 25

		# 统计
		coverage = model.trees_count / (model.n**2) * 100
		stats = [
			f"Step: {model.step_count:,}",
			f"Speed: {steps_per_frame} steps/frame",
			f"",
			f"Trees: {model.trees_count:,}  ({coverage:.1f}%)",
			f"Burning: {model.burning_count:,}",
			f"Total fires: {model.total_fires:,}",
			f"Last fire size: {model.last_fire_size:,}",
		]
		if len(model.fire_sizes) > 0:
			avg = np.mean(model.fire_sizes)
			med = np.median(model.fire_sizes)
			mx = max(model.fire_sizes)
			stats.extend([
				f"Avg fire size: {avg:.1f}",
				f"Median fire: {med:.0f}",
				f"Max fire: {mx:,}",
			])

		for s in stats:
			if s == "":
				y += 8
				continue
			text = self.font.render(s, True, TEXT_COLOR)
			self.screen.blit(text, (x, y))
			y += 20

		y += 10
		pygame.draw.line(self.screen, GRID_LINE, (x, y), (x + PANEL_WIDTH - 30, y), 1)
		y += 10

		# 参数显示
		param_title = self.font.render("Parameters:", True, ACCENT)
		self.screen.blit(param_title, (x, y))
		y += 22

		params = [
			f"p_growth:    {model.p_growth:.5f}  [G/g]",
			f"p_lightning: {model.p_lightning:.6f}  [L/l]",
			f"spread_base: {model.spread_base:.3f}  [B/b]",
			f"spread_max:  {model.spread_max:.3f}",
			f"S_k:         {model.s_k:.3f}",
			f"S_mid:       {model.s_mid:.0f}",
		]
		for s in params:
			text = self.font_small.render(s, True, DIM_TEXT)
			self.screen.blit(text, (x, y))
			y += 17

		y += 10
		pygame.draw.line(self.screen, GRID_LINE, (x, y), (x + PANEL_WIDTH - 30, y), 1)
		y += 10

		# 火灾大小分布图 (CCDF log-log)
		dist_title = self.font.render("CCDF  P(S>=s)  (log-log):", True, ACCENT)
		self.screen.blit(dist_title, (x, y))
		y += 25

		self.render_ccdf_plot(x, y, PANEL_WIDTH - 35, 180)
		y += 195

		# 帮助
		if self.show_help:
			y += 5
			pygame.draw.line(self.screen, GRID_LINE, (x, y), (x + PANEL_WIDTH - 30, y), 1)
			y += 8
			help_lines = [
				"SPACE  Pause/Resume",
				"R      Reset",
				"UP/DN  Speed +/-",
				"G/g    Growth rate +/-",
				"L/l    Lightning rate +/-",
				"B/b    Spread base +/-",
				"S      Screenshot",
				"H      Toggle help",
			]
			for h in help_lines:
				text = self.font_small.render(h, True, DIM_TEXT)
				self.screen.blit(text, (x, y))
				y += 16
		else:
			help_hint = self.font_small.render("Press H for controls", True, (80, 80, 90))
			self.screen.blit(help_hint, (x, y + 5))

	def render_ccdf_plot(self, ox, oy, w, h):
		"""在面板中绘制 CCDF log-log 图 (验证幂律的标准方法)
		   丢弃 finite-size 尾部, 只拟合小/中规模火灾的幂律区间."""
		model = self.model
		# 绘制背景
		rect = pygame.Rect(ox, oy, w, h)
		pygame.draw.rect(self.screen, (15, 15, 20), rect)
		pygame.draw.rect(self.screen, GRID_LINE, rect, 1)

		ccdf_sizes, ccdf_vals = model.get_fire_ccdf()
		if ccdf_sizes is None:
			msg = self.font_small.render("Collecting data...", True, DIM_TEXT)
			self.screen.blit(msg, (ox + w // 2 - 55, oy + h // 2 - 8))
			return

		log_x = np.log10(ccdf_sizes.astype(float))
		log_y = np.log10(ccdf_vals)

		# ── finite-size cutoff: 丢弃 s >= 系统大小 5% 的尾部 ──
		system_size = model.n * model.n
		cutoff_size = system_size * 0.01  # 上界: N^2 的 5%
		log_cutoff = np.log10(max(cutoff_size, 2.0))
		# 拟合下界: 丢弃面积 <= 2 的微小火灾 (统计噪声大)
		log_smin = np.log10(3.0)

		# 拟合区间掩码 (在全部数据上)
		fit_mask = (log_x >= log_smin) & (log_x <= log_cutoff)
		# 尾部区间掩码 (被 finite-size 截断的部分)
		tail_mask = log_x > log_cutoff

		# 下采样以避免画太多点 (最多 200 个)
		if len(log_x) > 200:
			idx = np.linspace(0, len(log_x) - 1, 200, dtype=int)
			log_x_draw = log_x[idx]
			log_y_draw = log_y[idx]
			tail_draw = tail_mask[idx]
		else:
			log_x_draw = log_x
			log_y_draw = log_y
			tail_draw = tail_mask[np.arange(len(log_x))] if len(log_x) == len(tail_mask) else np.zeros(len(log_x_draw),
				dtype=bool)

		margin = 30
		plot_x = ox + margin
		plot_y = oy + 5
		plot_w = w - margin - 10
		plot_h = h - margin - 5

		x_min, x_max = log_x.min(), log_x.max()
		y_min, y_max = log_y.min(), log_y.max()
		if x_max == x_min:
			x_max = x_min + 1
		if y_max == y_min:
			y_max = y_min + 1

		pad_x = (x_max - x_min) * 0.05
		pad_y = (y_max - y_min) * 0.05
		x_min -= pad_x
		x_max += pad_x
		y_min -= pad_y
		y_max += pad_y

		def to_screen(lx, ly):
			sx = plot_x + (lx - x_min) / (x_max - x_min) * plot_w
			sy = plot_y + plot_h - (ly - y_min) / (y_max - y_min) * plot_h
			return int(sx), int(sy)

		# 坐标轴
		pygame.draw.line(self.screen, (60, 60, 70), (plot_x, plot_y), (plot_x, plot_y + plot_h), 1)
		pygame.draw.line(self.screen, (60, 60, 70), (plot_x, plot_y + plot_h), (plot_x + plot_w, plot_y + plot_h), 1)

		# 画 finite-size cutoff 竖线
		if log_cutoff < x_max:
			cx, cy_top = to_screen(log_cutoff, y_max)
			cx2, cy_bot = to_screen(log_cutoff, y_min)
			pygame.draw.line(self.screen, (120, 50, 50), (cx, cy_top), (cx2, cy_bot), 1)
			cut_label = self.font_small.render("cutoff", True, (120, 50, 50))
			self.screen.blit(cut_label, (cx - 18, cy_top - 12))

		# 轴标签
		x_label = self.font_small.render("log(S)", True, DIM_TEXT)
		self.screen.blit(x_label, (plot_x + plot_w // 2 - 20, oy + h - 15))
		y_label = self.font_small.render("log P", True, DIM_TEXT)
		self.screen.blit(y_label, (ox + 2, plot_y + plot_h // 2 - 8))

		# 画数据点: 拟合区域用亮色, 尾部用暗红标记
		points = []
		for i in range(len(log_x_draw)):
			sx, sy = to_screen(log_x_draw[i], log_y_draw[i])
			points.append((sx, sy))
			if tail_draw[i]:
				# 尾部 (finite-size 受损区) 用暗红色
				pygame.draw.circle(self.screen, (120, 50, 50), (sx, sy), 2)
			else:
				pygame.draw.circle(self.screen, ACCENT2, (sx, sy), 2)

		# 连线
		if len(points) > 1:
			pygame.draw.lines(self.screen, (200, 140, 40), False, points, 1)

		# ── 拟合直线: 只用 cutoff 以内的数据 ──
		# (幂律: CCDF ~ s^{-(alpha-1)}, 所以 slope = -(alpha-1))
		fit_log_x = log_x[fit_mask]
		fit_log_y = log_y[fit_mask]

		if len(fit_log_x) >= 5:
			coeffs = np.polyfit(fit_log_x, fit_log_y, 1)
			slope = coeffs[0]

			# 拟合直线只画在拟合区间 [log_smin, log_cutoff] 内
			fit_x1 = max(x_min, log_smin)
			fit_x2 = min(x_max, log_cutoff)
			fit_y1 = coeffs[0] * fit_x1 + coeffs[1]
			fit_y2 = coeffs[0] * fit_x2 + coeffs[1]
			p1 = to_screen(fit_x1, fit_y1)
			p2 = to_screen(fit_x2, fit_y2)
			pygame.draw.line(self.screen, (80, 220, 120), p1, p2, 2)

			# 计算拟合优度 R²
			y_pred = coeffs[0] * fit_log_x + coeffs[1]
			ss_res = np.sum((fit_log_y - y_pred)**2)
			ss_tot = np.sum((fit_log_y - np.mean(fit_log_y))**2)
			r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

			# alpha = 1 - slope (CCDF 的斜率)
			alpha = 1.0 - slope
			n_fit = len(fit_log_x)
			info1 = self.font_small.render(f"slope={slope:.2f}", True, (80, 220, 120))
			info2 = self.font_small.render(f"a={alpha:.2f} R2={r_squared:.3f}", True, (80, 220, 120))
			info3 = self.font_small.render(f"fit n={n_fit}", True, (80, 220, 120))
			self.screen.blit(info1, (plot_x + plot_w - 78, plot_y + 3))
			self.screen.blit(info2, (plot_x + plot_w - 115, plot_y + 16))
			self.screen.blit(info3, (plot_x + 3, plot_y + 3))
		else:
			msg = self.font_small.render("Need more data...", True, DIM_TEXT)
			self.screen.blit(msg, (plot_x + 5, plot_y + 3))

	def render(self, paused, steps_per_frame):
		self.screen.fill(BG_COLOR)
		self.render_grid()
		self.render_panel(paused, steps_per_frame)
		pygame.display.flip()


# ─────────────────────── 主循环 ───────────────────────


def main():
	model = ForestFireModel(N)
	renderer = Renderer(model)

	paused = False
	steps_per_frame = STEPS_PER_FRAME
	running = True

	while running:
		# 事件处理
		for event in pygame.event.get():
			if event.type == pygame.QUIT:
				running = False

			elif event.type == pygame.KEYDOWN:
				if event.key == pygame.K_SPACE:
					paused = not paused
				elif event.key == pygame.K_r:
					model.reset()
				elif event.key == pygame.K_UP:
					steps_per_frame = min(steps_per_frame + 1, 50)
				elif event.key == pygame.K_DOWN:
					steps_per_frame = max(steps_per_frame - 1, 1)
				elif event.key == pygame.K_h:
					renderer.show_help = not renderer.show_help

				# 参数调节
				elif event.key == pygame.K_g:
					mods = pygame.key.get_mods()
					if mods & pygame.KMOD_SHIFT:
						model.p_growth = min(model.p_growth * 1.3, 0.1)
					else:
						model.p_growth = max(model.p_growth / 1.3, 0.0001)

				elif event.key == pygame.K_l:
					mods = pygame.key.get_mods()
					if mods & pygame.KMOD_SHIFT:
						model.p_lightning = min(model.p_lightning * 1.5, 0.01)
					else:
						model.p_lightning = max(model.p_lightning / 1.5, 0.000001)

				elif event.key == pygame.K_b:
					mods = pygame.key.get_mods()
					if mods & pygame.KMOD_SHIFT:
						model.spread_base = min(model.spread_base + 0.03, 0.9)
					else:
						model.spread_base = max(model.spread_base - 0.03, 0.0)

				elif event.key == pygame.K_s:
					# 截图
					fname = f"screenshot_{model.step_count}.png"
					pygame.image.save(renderer.screen, fname)
					print(f"Screenshot saved: {fname}")

		# 模拟
		if not paused:
			for _ in range(steps_per_frame):
				model.step()

		# 渲染
		renderer.render(paused, steps_per_frame)
		renderer.clock.tick(FPS)

	pygame.quit()
	sys.exit()


if __name__ == "__main__":
	main()
