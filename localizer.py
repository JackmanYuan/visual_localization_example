import cv2
import numpy as np
import pycolmap
import sqlite3


def build_K_dist(camera: pycolmap.Camera):

    model_name = camera.model.name if hasattr(camera.model, "name") else str(camera.model)
    p = np.array(camera.params, dtype=np.float32)

    if model_name == "SIMPLE_PINHOLE":
        f, cx, cy = p
        fx = fy = f
        dist = np.zeros((4,), dtype=np.float32)

    elif model_name == "PINHOLE":
        fx, fy, cx, cy = p
        dist = np.zeros((4,), dtype=np.float32)

    elif model_name == "SIMPLE_RADIAL":
        f, cx, cy, k1 = p
        fx = fy = f
        dist = np.array([k1, 0, 0, 0], dtype=np.float32)

    elif model_name == "RADIAL":
        f, cx, cy, k1, k2 = p
        fx = fy = f
        dist = np.array([k1, k2, 0, 0], dtype=np.float32)

    elif model_name == "OPENCV":
        fx, fy, cx, cy, k1, k2, p1, p2 = p
        dist = np.array([k1, k2, p1, p2], dtype=np.float32)

    else:
        raise ValueError(f"Unsupported camera model: {model_name}")

    K = np.array([
        [fx, 0, cx],
        [0, fy, cy],
        [0,  0,  1]
    ], dtype=np.float32)

    return K, dist


def cam_center_from_world_to_cam(R_wc, t_wc):
    return (-R_wc.T @ t_wc.reshape(3,1)).reshape(3,)


class ColmapLocalizer:

    def __init__(self, model_path, database_path):

        print("Loading COLMAP reconstruction...")
        self.recon = pycolmap.Reconstruction(model_path)

        cam = list(self.recon.cameras.values())[0]

        self.K, self.dist = build_K_dist(cam)

        print("Camera model:", cam.model.name)
        print("Camera params:", cam.params)
        print("Camera intrinsics:\n", self.K)
        print("Distortion:", self.dist)

        self.sift = cv2.SIFT_create()
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)

        print("Loading descriptors from database...")
        desc_dict = self.load_descriptors(database_path)

        print("Building 3D point descriptor index...")

        self.points3D_xyz = []
        self.points3D_desc = []

        for pid, p in self.recon.points3D.items():

            if len(p.track.elements) == 0:
                continue

            track = p.track.elements[0]

            image_id = track.image_id
            kp_idx = track.point2D_idx

            if image_id not in desc_dict:
                continue

            desc_img = desc_dict[image_id]

            # COLMAP sometimes has more points2D than descriptors
            if kp_idx >= len(desc_img):
                continue

            desc = desc_img[kp_idx]
            
            self.points3D_xyz.append(p.xyz)
            self.points3D_desc.append(desc)

        self.points3D_xyz = np.array(self.points3D_xyz, dtype=np.float32)
        self.points3D_desc = np.array(self.points3D_desc, dtype=np.float32)

        print("3D points with descriptors:", self.points3D_xyz.shape)


    def load_descriptors(self, db_path):

        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()

        cursor.execute("SELECT image_id, rows, cols, data FROM descriptors")

        desc_dict = {}

        for image_id, rows, cols, data in cursor.fetchall():

            desc = np.frombuffer(data, dtype=np.uint8)
            desc = desc.reshape(rows, cols)

            desc_dict[image_id] = desc.astype(np.float32)

        conn.close()

        print("Loaded descriptors for images:", len(desc_dict))

        return desc_dict


    def relocalize(self, img):

        print("\n========== New localization request ==========")

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        kp, desc = self.sift.detectAndCompute(gray, None)

        if desc is None or len(desc) < 10:
            print("No SIFT features detected")
            return None

        print("SIFT features:", len(kp))

        matches = self.matcher.knnMatch(desc, self.points3D_desc, k=2)

        print("Raw matches:", len(matches))

        good_matches = []

        for m_n in matches:

            if len(m_n) < 2:
                continue

            m, n = m_n

            if m.distance < 0.75 * n.distance:
                good_matches.append(m)

        print("Good matches:", len(good_matches))

        if len(good_matches) < 20:
            print("Not enough matches for PnP")
            return None

        pts2d = []
        pts3d = []

        for m in good_matches:

            pts2d.append(kp[m.queryIdx].pt)
            pts3d.append(self.points3D_xyz[m.trainIdx])

        pts2d = np.array(pts2d, dtype=np.float32)
        pts3d = np.array(pts3d, dtype=np.float32)

        print("PnP correspondences:", pts2d.shape)

        ok, rvec, tvec, inliers = cv2.solvePnPRansac(
            pts3d,
            pts2d,
            self.K,
            self.dist,
            flags=cv2.SOLVEPNP_ITERATIVE,
            iterationsCount=2000,
            reprojectionError=6,
            confidence=0.999
        )

        if not ok or inliers is None:
            print("PnP failed")
            return None

        print("PnP inliers:", len(inliers))

        R, _ = cv2.Rodrigues(rvec)

        pose = np.eye(4)
        pose[:3, :3] = R
        pose[:3, 3] = tvec.reshape(3)

        print("Estimated pose:\n", pose)

        return pose