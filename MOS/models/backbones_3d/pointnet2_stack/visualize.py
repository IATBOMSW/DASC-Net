import argparse
import os
import yaml
import numpy as np
import torch
import torch.nn as nn

import vispy
from vispy.scene import visuals, SceneCanvas
from matplotlib import pyplot as plt


class LaserScanVis:
    """Class that creates and handles a visualizer for a pointcloud"""
    def __init__(self, canvas, project=True, H=64, W=1024, fov_up=3.0, fov_down=-25.0):
        self.canvas = canvas
        self.project = project
        self.proj_H = H
        self.proj_W = W
        self.proj_fov_up = fov_up
        self.proj_fov_down = fov_down
        self.reset()

    def reset(self):
        """ Reset scan members. """
        self.points = np.zeros((0, 3), dtype=np.float32)  # [m, 3]: x, y, z
        self.remissions = np.zeros((0, 1), dtype=np.float32)  # [m ,1]: remission

        # projected range image - [H,W] range (-1 is no data)
        self.proj_range = np.full((self.proj_H, self.proj_W), -1,
                                  dtype=np.float32)

        # unprojected range (list of depths for each point)
        self.unproj_range = np.zeros((0, 1), dtype=np.float32)

        # projected point cloud xyz - [H,W,3] xyz coord (-1 is no data)
        self.proj_xyz = np.full((self.proj_H, self.proj_W, 3), -1,
                                dtype=np.float32)

        # projected remission - [H,W] intensity (-1 is no data)
        self.proj_remission = np.full((self.proj_H, self.proj_W), -1,
                                      dtype=np.float32)

        # projected index (for each pixel, what I am in the pointcloud)
        # [H,W] index (-1 is no data)
        self.proj_idx = np.full((self.proj_H, self.proj_W), -1,
                                dtype=np.int32)

        # for each point, where it is in the range image
        self.proj_x = np.zeros((0, 1), dtype=np.float32)  # [m, 1]: x
        self.proj_y = np.zeros((0, 1), dtype=np.float32)  # [m, 1]: y

        # mask containing for each pixel, if it contains a point or not
        self.proj_mask = np.zeros((self.proj_H, self.proj_W),
                                  dtype=np.int32)  # [H,W] mask

    def set_points(self, points, remissions=None):
        """ Set scan attributes (instead of opening from file)
        """
        # reset just in case there was an open structure
        self.reset()

        # check scan makes sense
        if not isinstance(points, np.ndarray):
            raise TypeError("Scan should be numpy array")

        # check remission makes sense
        if remissions is not None and not isinstance(remissions, np.ndarray):
            raise TypeError("Remissions should be numpy array")

        # put in attribute
        self.points = points  # get xyz
        if remissions is not None:
            self.remissions = remissions  # get remission
        else:
            self.remissions = np.zeros((points.shape[0]), dtype=np.float32)

        # if projection is wanted, then do it and fill in the structure
        if self.project:
            self.do_range_projection()


    def get_mpl_colormap(self, cmap_name):
        cmap = plt.get_cmap(cmap_name)

        # Initialize the matplotlib color map
        sm = plt.cm.ScalarMappable(cmap=cmap)

        # Obtain linear color range
        color_range = sm.to_rgba(np.linspace(0, 1, 256), bytes=True)[:, 2::-1]

        return color_range.reshape(256, 3).astype(np.float32) / 255.0

    def do_range_projection(self):
        """ Project a pointcloud into a spherical projection image.projection.
            Function takes no arguments because it can be also called externally
            if the value of the constructor was not set (in case you change your
            mind about wanting the projection)
        """
        # laser parameters
        fov_up = self.proj_fov_up / 180.0 * np.pi  # field of view up in rad
        fov_down = self.proj_fov_down / 180.0 * np.pi  # field of view down in rad
        fov = abs(fov_down) + abs(fov_up)  # get field of view total in rad

        # get depth of all points
        depth = np.linalg.norm(self.points, 2, axis=1)

        # get scan components
        scan_x = self.points[:, 0]
        scan_y = self.points[:, 1]
        scan_z = self.points[:, 2]

        # get angles of all points
        yaw = -np.arctan2(scan_y, scan_x)
        pitch = np.arcsin(scan_z / (depth + 1e-8))

        # get projections in image coords
        proj_x = 0.5 * (yaw / np.pi + 1.0)  # in [0.0, 1.0]
        proj_y = 1.0 - (pitch + abs(fov_down)) / fov  # in [0.0, 1.0]

        # scale to image size using angular resolution
        proj_x *= self.proj_W  # in [0.0, W]
        proj_y *= self.proj_H  # in [0.0, H]

        # round and clamp for use as index
        proj_x = np.floor(proj_x)
        proj_x = np.minimum(self.proj_W - 1, proj_x)
        proj_x = np.maximum(0, proj_x).astype(np.int32)  # in [0,W-1]
        self.proj_x = np.copy(proj_x)  # store a copy in orig order

        proj_y = np.floor(proj_y)
        proj_y = np.minimum(self.proj_H - 1, proj_y)
        proj_y = np.maximum(0, proj_y).astype(np.int32)  # in [0,H-1]
        self.proj_y = np.copy(proj_y)  # stope a copy in original order

        # copy of depth in original order
        self.unproj_range = np.copy(depth)

        # order in decreasing depth
        indices = np.arange(depth.shape[0])
        order = np.argsort(depth)[::-1]
        depth = depth[order]
        indices = indices[order]
        points = self.points[order]
        remission = self.remissions[order]
        proj_y = proj_y[order]
        proj_x = proj_x[order]

        # assing to images
        self.proj_range[proj_y, proj_x] = depth
        self.proj_xyz[proj_y, proj_x] = points
        self.proj_remission[proj_y, proj_x] = remission
        self.proj_idx[proj_y, proj_x] = indices
        self.proj_mask = (self.proj_idx > 0).astype(np.float32)

    def key_press(self, event):
        self.canvas.events.key_press.block()
        if event.key == 'Q' or event.key == 'Escape':
            # destroy the visualization
            self.canvas.close()
            vispy.app.quit()

    def draw(self, event):
        if self.canvas.events.key_press.blocked():
            self.canvas.events.key_press.unblock()

    def run(self, new_xyz, xyz, ball_idxs):
        # 转换为numpy数组
        new_xyz = new_xyz.cpu().numpy()
        xyz_np = xyz.cpu().numpy()
        ball_idxs_np = ball_idxs.cpu().numpy()

        new_xyz_num = ball_idxs.shape[0]
        ball_num = ball_idxs.shape[1]

        # 提取坐标并生成颜色
        xyz_points = xyz_np[ball_idxs_np]  # shape (new_xyz, 16, 3)
        xyz_points = xyz_points.reshape(-1, 3)  # shape (4096 * 16, 3)

        # 生成颜色，确保每组16个点颜色相同
        num_colors = new_xyz_num
        colors_base = np.zeros((num_colors, 3))

        colors_base[:num_colors//3] = np.random.rand(num_colors//3, 3) * [1, 1, 0]
        colors_base[num_colors//3 : 2*num_colors//3] = np.random.rand((2*num_colors//3 - num_colors//3), 3) * [0, 1, 1]
        colors_base[2 * num_colors // 3:] = np.random.rand((num_colors - 2*num_colors // 3),3) * [1, 0, 1]

        # colors_base = np.random.rand(num_colors, 3)
        colors_base = np.hstack([colors_base, np.ones((colors_base.shape[0], 1))])
        colors_base[:, :3] = colors_base[:, :3] * 0.5 + 0.5
        colors_xyz = np.repeat(colors_base, ball_num, axis=0) # shape (4096 * 16, 4)


        # # new canvas prepared for visualizing data
        # self.canvas = SceneCanvas(keys='interactive', show=True)
        # canvas.bgcolor = 'white'
        # interface (n next, b back, q quit, very simple)
        self.canvas.events.key_press.connect(self.key_press)
        self.canvas.events.draw.connect(self.draw)
        # grid
        grid = self.canvas.central_widget.add_grid()

        if new_xyz is not None:
            # laserscan part
            scan_view = vispy.scene.widgets.ViewBox(
                border_color='white', parent=self.canvas.scene)
            grid.add_widget(scan_view, 0, 0)
            scan_vis = visuals.Markers()
            scan_view.camera = 'turntable'
            scan_view.add(scan_vis)
            visuals.XYZAxis(parent=scan_view.scene)

            # put in attribute
            points = new_xyz[:, 0:3]  # get xyz
            remissions = np.linalg.norm(new_xyz[:, :3], 2, axis=1)
            # remissions = scan[:, 3]  # get remission
            self.set_points(points, remissions)
            scan_vis.set_data(self.points, face_color=colors_base, edge_color=colors_base, size=1)


        if xyz_np is not None:
            # print("Using semantics in visualizer")
            map_view = vispy.scene.widgets.ViewBox(
                border_color='white', parent=self.canvas.scene)
            grid.add_widget(map_view, 0, 1)
            map_vis = visuals.Markers()
            map_view.camera = 'turntable'
            map_view.add(map_vis)
            visuals.XYZAxis(parent=map_view.scene)

            # put in attribute
            points = xyz_points[:, 0:3]  # get xyz
            remissions = np.linalg.norm(xyz_points[:, :3], 2, axis=1)
            # remissions = scan[:, 3]  # get remission
            self.set_points(points, remissions)

            map_vis.set_data(points, face_color=colors_xyz, edge_color=colors_xyz, size=1)

        vispy.app.run()

    # def run(self, scan1=None, scan2=None):
    #     # new canvas prepared for visualizing data
    #     canvas = SceneCanvas(keys='interactive', show=True)
    #     # grid
    #     grid = canvas.central_widget.add_grid()
    #
    #     if scan1 is not None:
    #         # laserscan part
    #         scan_view = vispy.scene.widgets.ViewBox(
    #             border_color='white', parent=canvas.scene)
    #         grid.add_widget(scan_view, 0, 0)
    #         scan_vis = visuals.Markers()
    #         scan_view.camera = 'turntable'
    #         scan_view.add(scan_vis)
    #         visuals.XYZAxis(parent=scan_view.scene)
    #
    #         # put in attribute
    #         points = scan1[:, 0:3]  # get xyz
    #         remissions = np.linalg.norm(scan1[:, :3], 2, axis=1)
    #         # remissions = scan[:, 3]  # get remission
    #         self.set_points(points, remissions)
    #
    #         # plot scan
    #         power = 16
    #         # print()
    #         range_data = np.copy(self.unproj_range)
    #         # print(range_data.max(), range_data.min())
    #         range_data = range_data ** (1 / power)
    #         # print(range_data.max(), range_data.min())
    #         viridis_range = ((range_data - range_data.min()) /
    #                          (range_data.max() - range_data.min()) *
    #                          255).astype(np.uint8)
    #         viridis_map = self.get_mpl_colormap("viridis")
    #         viridis_colors = viridis_map[viridis_range]
    #         scan_vis.set_data(self.points,
    #                           face_color=viridis_colors[..., ::-1],
    #                           edge_color=viridis_colors[..., ::-1],
    #                           size=1)
    #
    #     if scan2 is not None:
    #         # print("Using semantics in visualizer")
    #         map_view = vispy.scene.widgets.ViewBox(
    #             border_color='white', parent=canvas.scene)
    #         grid.add_widget(map_view, 0, 1)
    #         map_vis = visuals.Markers()
    #         map_view.camera = 'turntable'
    #         map_view.add(map_vis)
    #         visuals.XYZAxis(parent=map_view.scene)
    #
    #         # put in attribute
    #         points = scan2[:, 0:3]  # get xyz
    #         remissions = np.linalg.norm(scan2[:, :3], 2, axis=1)
    #         # remissions = scan[:, 3]  # get remission
    #         self.set_points(points, remissions)
    #
    #         # plot scan
    #         power = 16
    #         # print()
    #         range_data = np.copy(self.unproj_range)
    #         # print(range_data.max(), range_data.min())
    #         range_data = range_data ** (1 / power)
    #         # print(range_data.max(), range_data.min())
    #         viridis_range = ((range_data - range_data.min()) /
    #                          (range_data.max() - range_data.min()) *
    #                          255).astype(np.uint8)
    #         viridis_map = self.get_mpl_colormap("viridis")
    #         viridis_colors = viridis_map[viridis_range]
    #         map_vis.set_data(self.points,
    #                           face_color=viridis_colors[..., ::-1],
    #                           edge_color=viridis_colors[..., ::-1],
    #                           size=1)
    #
    #
    #     vispy.app.run()



class VoxelLaserScanVis(LaserScanVis):
    def __init__(self, canvas, project=False, H=64, W=1024, fov_up=3.0, fov_down=-25.0):
        super(VoxelLaserScanVis, self).__init__(canvas)
        self.canvas = canvas

    def run(self, new_xyz, xyz):
        # 转换为numpy数组
        new_xyz_np = new_xyz.cpu().numpy()
        xyz_np = xyz.cpu().numpy()


        # # new canvas prepared for visualizing data
        # self.canvas = SceneCanvas(keys='interactive', show=True)
        # canvas.bgcolor = 'white'
        # interface (n next, b back, q quit, very simple)
        self.canvas.events.key_press.connect(self.key_press)
        self.canvas.events.draw.connect(self.draw)
        # grid
        grid = self.canvas.central_widget.add_grid()

        if new_xyz_np is not None:
            # laserscan part
            scan_view = vispy.scene.widgets.ViewBox(
                border_color='white', parent=self.canvas.scene)
            grid.add_widget(scan_view, 0, 0)
            scan_vis = visuals.Markers()
            scan_view.camera = 'turntable'
            scan_view.add(scan_vis)
            visuals.XYZAxis(parent=scan_view.scene)

            colors_base = np.random.rand(new_xyz_np.shape[0], 3)
            colors_base = np.hstack([colors_base, np.ones((colors_base.shape[0], 1))])
            colors_base[:, :3] = colors_base[:, :3] * 0.5 + 0.5

            # put in attribute
            points = new_xyz_np[:, 0:3]  # get xyz
            remissions = np.linalg.norm(new_xyz_np[:, :3], 2, axis=1)
            # remissions = scan[:, 3]  # get remission
            self.set_points(points, remissions)
            scan_vis.set_data(self.points, face_color=colors_base, edge_color=colors_base, size=1)


        if xyz_np is not None:
            # print("Using semantics in visualizer")
            map_view = vispy.scene.widgets.ViewBox(
                border_color='white', parent=self.canvas.scene)
            grid.add_widget(map_view, 0, 1)
            map_vis = visuals.Markers()
            map_view.camera = 'turntable'
            map_view.add(map_vis)
            visuals.XYZAxis(parent=map_view.scene)

            colors_base = np.random.rand(xyz_np.shape[0], 3)
            colors_base = np.hstack([colors_base, np.ones((colors_base.shape[0], 1))])
            colors_base[:, :3] = colors_base[:, :3] * 0.5 + 0.5

            # put in attribute
            points = xyz_np[:, 0:3]  # get xyz
            remissions = np.linalg.norm(xyz_np[:, :3], 2, axis=1)
            # remissions = scan[:, 3]  # get remission
            self.set_points(points, remissions)

            map_vis.set_data(points, face_color=colors_base, edge_color=colors_base, size=1)

        vispy.app.run()


if __name__ == "__main__":
    # 假设xyz和ball_idxs是torch张量
    new_xyz = torch.randn(4096, 3)
    xyz = torch.randn(59567, 3)
    ball_idxs = torch.randint(0, 59567, (4096, 16))

    # # new canvas prepared for visualizing data
    # canvas = SceneCanvas(keys='interactive', show=True)
    # vis = LaserScanVis(canvas=canvas)
    # vis.run(new_xyz=new_xyz, xyz=xyz, ball_idxs=ball_idxs)

    canvas = SceneCanvas(keys='interactive', show=True)
    vis = VoxelLaserScanVis(canvas=canvas)
    vis.run(new_xyz=new_xyz, xyz=xyz)

    print("test")

