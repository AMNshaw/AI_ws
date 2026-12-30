// Offline copy of ScanContextLoopClosureDetector::refineWithICP (lio_slam_shaw):
// same voxel size, GICP settings, initial guess (candidate pose + SC yaw) and
// PCL fitness score, run for a list of (query, candidate) jobs.
//
//   gicp_verify frames.txt jobs.txt out.csv [--init-xy]
//   frames.txt  one line per keyframe: path.bin r00 r01 r02 tx r10 ... tz  (T_world_lidar, small coordinates)
//   jobs.txt    q c yaw_rad n f1 .. fn     (f = frames of the local map around c)
//               with --init-xy: q c yaw_rad x y n f1 .. fn, a full start pose T_c_q instead of a turn only
//   out.csv     q,c,converged,fitness,inlier05,inlier10,x,y,yaw,ms   (T_c_q after alignment)
//
// Two differences from the SLAM: the map is built in the candidate's lidar frame
// (float precision), and besides PCL's fitness (mean squared nearest distance over
// ALL source points, no distance limit) it reports the share of source points
// with a map point within 0.5 m and 1.0 m.
#include <pcl/common/transforms.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/kdtree/kdtree_flann.h>
#include <pcl/point_types.h>
#include <pcl/registration/gicp.h>

#include <chrono>
#include <fstream>
#include <iostream>
#include <sstream>

using P = pcl::PointXYZ;
using Cloud = pcl::PointCloud<P>;

struct Job { int q, c; double yaw, x = 0, y = 0; std::vector<int> map; };

// Same rules as lc/mulran.py load_scan: drop (0,0,0) returns and points within 2.5 m.
Cloud::Ptr load(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    std::vector<float> b(65536 * 4);
    f.read(reinterpret_cast<char*>(b.data()), b.size() * 4);
    if (f.gcount() != static_cast<std::streamsize>(b.size() * 4)) throw std::runtime_error("bad scan " + path);
    auto c = std::make_shared<Cloud>();
    for (size_t i = 0; i < b.size(); i += 4)
        if (b[i] * b[i] + b[i + 1] * b[i + 1] >= 2.5f * 2.5f) c->emplace_back(b[i], b[i + 1], b[i + 2]);
    return c;
}

Cloud::Ptr down(const Cloud::Ptr& in) {
    pcl::VoxelGrid<P> v;
    v.setLeafSize(0.4f, 0.4f, 0.4f);
    v.setInputCloud(in);
    auto out = std::make_shared<Cloud>();
    v.filter(*out);
    return out;
}

int main(int argc, char** argv) {
    const bool init_xy = argc == 5 && std::string(argv[4]) == "--init-xy";
    if (argc != 4 && !init_xy) { std::cerr << "usage: gicp_verify frames.txt jobs.txt out.csv [--init-xy]\n"; return 1; }
    std::vector<std::string> paths;
    std::vector<Eigen::Isometry3d> T;
    std::string line;
    for (std::ifstream f(argv[1]); std::getline(f, line);) {
        std::istringstream s(line);
        std::string p;
        s >> p;
        Eigen::Isometry3d M = Eigen::Isometry3d::Identity();
        for (int r = 0; r < 3; ++r) for (int c = 0; c < 4; ++c) s >> M.matrix()(r, c);
        paths.push_back(p);
        T.push_back(M);
    }
    std::vector<Job> jobs;
    for (std::ifstream f(argv[2]); std::getline(f, line);) {
        std::istringstream s(line);
        Job j; int n;
        s >> j.q >> j.c >> j.yaw;
        if (init_xy) s >> j.x >> j.y;
        s >> n;
        j.map.resize(n);
        for (int& x : j.map) s >> x;
        jobs.push_back(j);
    }
    std::vector<char> need(paths.size(), 0);
    for (const auto& j : jobs) { need[j.q] = 1; for (int f : j.map) need[f] = 1; }
    std::vector<Cloud::Ptr> scans(paths.size());
#pragma omp parallel for schedule(dynamic)
    for (size_t i = 0; i < paths.size(); ++i) if (need[i]) scans[i] = load(paths[i]);

    std::vector<std::string> out(jobs.size());
#pragma omp parallel for schedule(dynamic)
    for (size_t k = 0; k < jobs.size(); ++k) {
        const Job& j = jobs[k];
        const auto t0 = std::chrono::steady_clock::now();
        auto map = std::make_shared<Cloud>();
        for (int f : j.map) {
            Cloud t;
            pcl::transformPointCloud(*scans[f], t, (T[j.c].inverse() * T[f]).matrix().cast<float>());
            *map += t;
        }
        const auto target = down(map);
        Eigen::Isometry3d init(Eigen::AngleAxisd(j.yaw, Eigen::Vector3d::UnitZ()));
        init.pretranslate(Eigen::Vector3d(j.x, j.y, 0));
        auto source = std::make_shared<Cloud>();
        pcl::transformPointCloud(*down(scans[j.q]), *source, init.matrix().cast<float>());

        pcl::GeneralizedIterativeClosestPoint<P, P> g;
        g.setMaxCorrespondenceDistance(1.5);
        g.setMaximumIterations(100);
        g.setTransformationEpsilon(1e-6);
        g.setEuclideanFitnessEpsilon(1e-6);
        g.setInputSource(source);
        g.setInputTarget(target);
        Cloud aligned;
        g.align(aligned);
        const double fit = g.getFitnessScore();

        pcl::KdTreeFLANN<P> tree;
        tree.setInputCloud(target);
        std::vector<int> id(1);
        std::vector<float> d2(1);
        int n5 = 0, n10 = 0;
        for (const P& p : aligned) {
            tree.nearestKSearch(p, 1, id, d2);
            n5 += d2[0] < 0.25f;
            n10 += d2[0] < 1.0f;
        }
        const Eigen::Matrix4d R = g.getFinalTransformation().cast<double>() * init.matrix();
        std::ostringstream s;
        s << j.q << ',' << j.c << ',' << g.hasConverged() << ',' << fit << ',' << double(n5) / aligned.size() << ','
          << double(n10) / aligned.size() << ',' << R(0, 3) << ',' << R(1, 3) << ',' << std::atan2(R(1, 0), R(0, 0)) << ','
          << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        out[k] = s.str();
    }
    std::ofstream f(argv[3]);
    f << "q,c,converged,fitness,inlier05,inlier10,x,y,yaw,ms\n";
    for (const auto& s : out) f << s << '\n';
}
