import numpy as np
from typing import List, Iterable, Tuple


Unoccupied: int = 0
Occupied: int = 1
Dilated: int = 2


class VoxelMap:
	"""Python implementation of voxel_map::VoxelMap.

	使用一维数组存储三维栅格, 索引规则与 C++ 版本一致:
		idx = x * 1 + y * size_x + z * size_x * size_y
	其中 step = (1, size_x, size_x * size_y).
	"""

	def __init__(
		self,
		size: Iterable[int],
		origin: Iterable[float],
		vox_scale: float,
	) -> None:
		size = np.asarray(size, dtype=int)
		origin = np.asarray(origin, dtype=float)

		assert size.shape == (3,)
		assert origin.shape == (3,)

		self.map_size: np.ndarray = size
		self.o: np.ndarray = origin
		self.scale: float = float(vox_scale)

		self.vox_num: int = int(np.prod(self.map_size))
		# 与 C++ Eigen::Vector3i(1, mapSize(0), mapSize(1) * mapSize(0)) 一致
		self.step: np.ndarray = np.array(
			[1, self.map_size[0], self.map_size[1] * self.map_size[0]],
			dtype=int,
		)

		# 预计算膨胀所需的 26 邻域偏移 (在一维索引分解的三个分量上)
		sy = int(self.step[1])
		sz = int(self.step[2])
		self._neighbor_deltas: np.ndarray = np.array(
			[
				(-1, -sy, -sz),
				(-1, -sy, 0),
				(-1, -sy, sz),
				(-1, 0, -sz),
				(-1, 0, 0),
				(-1, 0, sz),
				(-1, sy, -sz),
				(-1, sy, 0),
				(-1, sy, sz),
				(0, -sy, -sz),
				(0, -sy, 0),
				(0, -sy, sz),
				(0, 0, -sz),
				(0, 0, sz),
				(0, sy, -sz),
				(0, sy, 0),
				(0, sy, sz),
				(1, -sy, -sz),
				(1, -sy, 0),
				(1, -sy, sz),
				(1, 0, -sz),
				(1, 0, 0),
				(1, 0, sz),
				(1, sy, -sz),
				(1, sy, 0),
				(1, sy, sz),
			],
			dtype=int,
		)

		# 体素中心偏移: o + 0.5 * scale
		self.oc: np.ndarray = self.o + np.full(3, 0.5 * self.scale, dtype=float)

		# bounds = (mapSize - 1) * step
		self.bounds: np.ndarray = (self.map_size - 1) * self.step

		# stepScale = step.cast<double>().cwiseInverse() * scale
		self.step_scale: np.ndarray = (1.0 / self.step.astype(float)) * self.scale

		# 一维体素数组
		self.voxels: np.ndarray = np.full(self.vox_num, Unoccupied, dtype=np.uint8)

		# 膨胀后的表面体素 (以一维索引或三维索引存储, 这里使用三维 int 向量)
		self.surf: List[np.ndarray] = []

	# ------------------------ 基本信息接口 ------------------------
	def getSize(self) -> np.ndarray:
		return self.map_size.copy()

	def getScale(self) -> float:
		return self.scale

	def getOrigin(self) -> np.ndarray:
		return self.o.copy()

	def getCorner(self) -> np.ndarray:
		return self.map_size.astype(float) * self.scale + self.o

	def getVoxels(self) -> np.ndarray:
		return self.voxels

	# ------------------------ 坐标/索引辅助 ------------------------
	def _inside(self, idx: np.ndarray) -> bool:
		return bool(
			(idx[0] >= 0)
			and (idx[1] >= 0)
			and (idx[2] >= 0)
			and (idx[0] < self.map_size[0])
			and (idx[1] < self.map_size[1])
			and (idx[2] < self.map_size[2])
		)

	def _id_to_offset(self, idx: np.ndarray) -> int:
		# Eigen::Vector3i::dot
		return int(idx[0] * self.step[0] + idx[1] * self.step[1] + idx[2] * self.step[2])

	def posI2D(self, idx: Iterable[int]) -> np.ndarray:
		idx = np.asarray(idx, dtype=int)
		return idx.astype(float) * self.scale + self.oc

	def posD2I(self, pos: Iterable[float]) -> np.ndarray:
		pos = np.asarray(pos, dtype=float)
		return ((pos - self.o) / self.scale).astype(int)

	# ------------------------ 占据/释放 ------------------------
	def setOccupiedId(self, idx: Iterable[int]) -> None:
		"""对应 C++: setOccupied(const Eigen::Vector3i &id)."""

		idx = np.asarray(idx, dtype=int)
		if self._inside(idx):
			ofst = self._id_to_offset(idx)
			self.voxels[ofst] = Occupied

	def setOccupied(self, pos: Iterable[float]) -> None:
		"""对应 C++: setOccupied(const Eigen::Vector3d &pos)."""

		idx = self.posD2I(pos)
		if self._inside(idx):
			ofst = self._id_to_offset(idx)
			self.voxels[ofst] = Occupied

	def setFree(self, pos: Iterable[float], rng: float) -> None:
		"""将以 pos 为中心、边长约 2*rng 的立方范围内体素设为 Unoccupied.

		对应 C++: setFree(const Eigen::Vector3d &pos, double range).
		"""

		pos = np.asarray(pos, dtype=float)
		rng = float(rng)

		# 三重循环, 步长为 scale
		x0, y0, z0 = pos
		s = self.scale
		xi = x0 - rng
		while xi < x0 + rng:
			yi = y0 - rng
			while yi < y0 + rng:
				zi = z0 - rng
				while zi < z0 + rng:
					tmp_pos = np.array([xi, yi, zi], dtype=float)
					idx = self.posD2I(tmp_pos)
					if self._inside(idx):
						ofst = self._id_to_offset(idx)
						self.voxels[ofst] = Unoccupied
					zi += s
				yi += s
			xi += s

	def resetOcc(self, pos: Iterable[float], rng: float) -> None:
		"""将范围内体素重新标记为 Occupied.

		C++ 中 resetOcc 的三重循环有明显书写错误, 这里按 setFree 的方式对称实现。
		"""

		pos = np.asarray(pos, dtype=float)
		rng = float(rng)
		x0, y0, z0 = pos
		s = self.scale
		xi = x0 - rng
		while xi < x0 + rng:
			yi = y0 - rng
			while yi < y0 + rng:
				zi = z0 - rng
				while zi < z0 + rng:
					tmp_pos = np.array([xi, yi, zi], dtype=float)
					idx = self.posD2I(tmp_pos)
					if self._inside(idx):
						ofst = self._id_to_offset(idx)
						self.voxels[ofst] = Occupied
					zi += s
				yi += s
			xi += s

	# ------------------------ 膨胀 ------------------------
	def _dilate_once_from(self, x: int, y: int, z: int, frontier: List[np.ndarray]) -> None:
		"""等价于 VOXEL_DILATER 宏的一次调用, 以 (x,y,z) 为中心扩展 26 邻域.

		为了保持边界条件一致, 这里基本照搬宏中的逻辑。
		"""

		bx, by, bz = int(self.bounds[0]), int(self.bounds[1]), int(self.bounds[2])
		ck = (x == 0) or (x == bx) or (y == 0) or (y == by) or (z == 0) or (z == bz)

		# 使用预计算好的 26 邻域偏移, 减少每次调用的 Python 分配开销
		for dx, dy, dz in self._neighbor_deltas:
			i = x + int(dx)
			j = y + int(dy)
			k = z + int(dz)
			# 与宏中的分支逻辑一致: 只有在 ck 时才检查 i/j/k 范围; 非 ck 直接依赖 ofst 下标正确
			if ck:
				if not (0 <= i <= bx and 0 <= j <= by and 0 <= k <= bz):
					continue
			ofst = i + j + k
			if self.voxels[ofst] == Unoccupied:
				self.voxels[ofst] = Dilated
				frontier.append(np.array([i, j, k], dtype=int))

	def dilate(self, r: int) -> None:
		if r <= 0:
			return

		# 优先使用 SciPy 的 binary_dilation 进行快速 3D 膨胀
		try:
			from scipy.ndimage import binary_dilation
		except ImportError:
			# 未安装 SciPy 时退回到原始的逐层 BFS 实现
			lvec: List[np.ndarray] = []
			cvec: List[np.ndarray] = []

			bx, by, bz = int(self.bounds[0]), int(self.bounds[1]), int(self.bounds[2])
			sy = int(self.step[1])
			sz = int(self.step[2])

			# 第一轮: 找所有 Occupied, 以 (x,y,z) 为 (i,j,k) 型索引
			for x in range(0, bx + 1):
				for y in range(0, by + 1, sy):
					for z in range(0, bz + 1, sz):
						if self.voxels[x + y + z] == Occupied:
							self._dilate_once_from(x, y, z, cvec)

			# 后续 r-1 轮
			for _ in range(1, r):
				lvec, cvec = cvec, lvec  # 交换
				cvec.clear()
				for idx in lvec:
					x, y, z = int(idx[0]), int(idx[1]), int(idx[2])
					self._dilate_once_from(x, y, z, cvec)
				lvec.clear()

			# 记录膨胀后的表面
			self.surf = [idx.copy() for idx in cvec]
			return

		# SciPy 快速路径: 将体素视为 3D 二值体, 做 r 次 26 邻域膨胀
		occ_mask = self.voxels != Unoccupied
		occ_3d = occ_mask.reshape(self.map_size[0], self.map_size[1], self.map_size[2])
		structure = np.ones((3, 3, 3), dtype=bool)
		dilated_r = binary_dilation(occ_3d, structure=structure, iterations=int(r))
		if r > 1:
			dilated_prev = binary_dilation(occ_3d, structure=structure, iterations=int(r) - 1)
		else:
			dilated_prev = occ_3d

		occ_flat = occ_3d.ravel()
		dilated_flat = dilated_r.ravel()
		new_vox = np.full_like(self.voxels, Unoccupied)
		# 原始占据保持为 Occupied, 新扩张区域设为 Dilated
		new_vox[occ_flat] = Occupied
		new_vox[np.logical_and(dilated_flat, ~occ_flat)] = Dilated
		self.voxels = new_vox

		# 记录“最后一圈”的膨胀表面: distance==r 的体素
		surf_mask = np.logical_and(dilated_r, ~dilated_prev)
		coords = np.stack(np.nonzero(surf_mask), axis=1)  # (N,3) in (ix,iy,iz)
		self.surf = []
		if coords.size > 0:
			step0, step1, step2 = int(self.step[0]), int(self.step[1]), int(self.step[2])
			for ix, iy, iz in coords:
				self.surf.append(
					np.array([ix * step0, iy * step1, iz * step2], dtype=int)
				)

	# ------------------------ 表面查询 ------------------------
	def getSurfInBox(
		self,
		center: Iterable[int],
		half_width: int,
	) -> List[np.ndarray]:
		center = np.asarray(center, dtype=int)
		pts: List[np.ndarray] = []
		sy = int(self.step[1])
		sz = int(self.step[2])

		for idx in self.surf:
			x, y, z = int(idx[0]), int(idx[1]), int(idx[2])
			if (
				abs(x - center[0]) <= half_width
				and abs(y // sy - center[1]) <= half_width
				and abs(z // sz - center[2]) <= half_width
			):
				pts.append(idx.astype(float) * self.step_scale + self.oc)
		return pts

	def getSurf(self) -> List[np.ndarray]:
		return [idx.astype(float) * self.step_scale + self.oc for idx in self.surf]

	# ------------------------ 查询占据状态 ------------------------
	def query(self, pos_or_idx: Iterable[float]) -> bool:
		"""若在地图外, 返回 True (视为占据), 与 C++ 版本一致."""

		arr = np.asarray(pos_or_idx)
		if arr.dtype.kind in {"i", "u"}:
			idx = arr.astype(int)
		else:
			idx = self.posD2I(arr.astype(float))

		if self._inside(idx):
			ofst = self._id_to_offset(idx)
			return bool(self.voxels[ofst])
		else:
			return True
