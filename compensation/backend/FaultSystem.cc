


#include <ignition/gazebo/System.hh>
#include <ignition/gazebo/Model.hh>
#include <ignition/gazebo/Link.hh>
#include <ignition/gazebo/Util.hh>
#include <ignition/gazebo/components/JointPosition.hh>
#include <ignition/gazebo/components/JointVelocity.hh>
#include <ignition/gazebo/components/JointPositionReset.hh>
#include <ignition/gazebo/components/JointVelocityReset.hh>
#include <ignition/gazebo/components/JointForceCmd.hh>
#include <ignition/gazebo/components/Link.hh>
#include <ignition/gazebo/components/Collision.hh>
#include <ignition/gazebo/components/ContactSensorData.hh>
#include <ignition/gazebo/components/Model.hh>
#include <ignition/gazebo/components/Name.hh>
#include <ignition/gazebo/components/ParentEntity.hh>
#include <ignition/gazebo/components/LinearVelocityCmd.hh>
#include <ignition/gazebo/components/AngularVelocityCmd.hh>
#include <ignition/gazebo/components/PoseCmd.hh>
#include <ignition/plugin/Register.hh>
#include <ignition/common/SignalHandler.hh>
#include <sdf/Element.hh>
#include <arpa/inet.h>
#include <sys/socket.h>
#include <poll.h>
#include <unistd.h>
#include <array>
#include <atomic>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <sstream>
#include <iomanip>
#include <string>

namespace ig = ignition::gazebo;
namespace comp = ignition::gazebo::components;

class FaultSystem : public ig::System, public ig::ISystemConfigure,
                    public ig::ISystemPreUpdate, public ig::ISystemPostUpdate {
 public:
  ~FaultSystem() override { if (fd_ >= 0) close(fd_); }
  void Configure(const ig::Entity &entity,
                 const std::shared_ptr<const sdf::Element> &sdf,
                 ig::EntityComponentManager &ecm, ig::EventManager &) override {
    model_ = ig::Model(entity);
    if (sdf->HasElement("port")) port_ = sdf->Get<int>("port");
    report_contacts_ = sdf->HasElement("bridge_contacts") && sdf->Get<bool>("bridge_contacts");
    if (sdf->HasElement("kp")) kp_ = sdf->Get<double>("kp");
    if (sdf->HasElement("kd")) kd_ = sdf->Get<double>("kd");
    if (sdf->HasElement("effort_limit")) limit_ = sdf->Get<double>("effort_limit");
    const std::array<std::string, 6> legs{"LF", "LM", "LR", "RF", "RM", "RR"};
    const std::array<std::string, 3> joints{"coxa", "femur", "tibla"};
    for (int i = 0; i < 18; ++i) {
      const auto name = joints[i%3] + "_" + legs[i/3] + "_joint";
      joints_[i] = model_.JointByName(ecm, name);
      if (!joints_[i]) throw std::runtime_error("Missing joint " + name);
      if (!ecm.Component<comp::JointPosition>(joints_[i]))
        ecm.CreateComponent(joints_[i], comp::JointPosition());
      if (!ecm.Component<comp::JointVelocity>(joints_[i]))
        ecm.CreateComponent(joints_[i], comp::JointVelocity());
      ecm.CreateComponent(joints_[i], comp::JointForceCmd({0.0}));
    }
    base_ = model_.LinkByName(ecm, "base_link");


    if (!base_) {
      base_ = model_.LinkByName(ecm, "base_footprint");
      base_offset_ = ignition::math::Vector3d(0,0,0.1160910821576746);
    }
    if (!base_) throw std::runtime_error("Missing base link");
    ig::Link(base_).EnableVelocityChecks(ecm);
    strengths_.fill(1.0);
    fd_ = socket(AF_INET, SOCK_DGRAM, 0);
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    address.sin_port = htons(port_);
    if (bind(fd_, reinterpret_cast<sockaddr*>(&address), sizeof(address)) < 0)
      throw std::runtime_error("Cannot bind fault backend UDP port");
    signal_handler_.AddCallback([this](int) { stopping_.store(true); });
    std::cout << "FAULT_BACKEND_READY port=" << port_
              << " joints=18 dt=0.001 control_dt=0.02" << std::endl;
  }

  void PreUpdate(const ig::UpdateInfo &info, ig::EntityComponentManager &ecm) override {
    if (info.paused) return;
    if (report_contacts_ && !contact_entities_ready_) setupContacts(ecm);
    if (clear_reset_commands_) {



      for (auto entity:reset_links_) {
        ecm.RemoveComponent<comp::LinearVelocityCmd>(entity);
        ecm.RemoveComponent<comp::AngularVelocityCmd>(entity);
      }
      ecm.RemoveComponent<comp::WorldPoseCmd>(model_.Entity());
      clear_reset_commands_ = false;
    }
    if (ticks_ % 20 == 0) {



      pollfd pfd{fd_, POLLIN, 0};
      int ready = 0;
      while (!stopping_.load() && (ready = poll(&pfd, 1, 250)) <= 0) {}
      if (ready > 0 && !stopping_.load()) {
        char buf[8192]; socklen_t n = sizeof(peer_);
        const int bytes = recvfrom(fd_, buf, sizeof(buf)-1, 0,
                                   reinterpret_cast<sockaddr*>(&peer_), &n);
        if (bytes > 0) {
          buf[bytes] = 0;
          std::istringstream input(buf);
          char kind; input >> kind >> sequence_;
          if (kind == 'R') {
            double x,y,z,roll,pitch,yaw;
            input >> x >> y >> z >> roll >> pitch >> yaw;
            for (double &q : target_) input >> q;
            if (input) {
              model_.SetWorldPoseCmd(ecm, ignition::math::Pose3d(x,y,z,roll,pitch,yaw));
              reset_links_.clear();
              ecm.Each<comp::Link>([&](const ig::Entity &e, const comp::Link *) {

                auto *parent = ecm.Component<comp::ParentEntity>(e);
                if (parent && parent->Data() == model_.Entity()) {
                  ig::Link(e).SetLinearVelocity(ecm, ignition::math::Vector3d::Zero);
                  ig::Link(e).SetAngularVelocity(ecm, ignition::math::Vector3d::Zero);
                  reset_links_.push_back(e);
                }
                return true;
              });
              clear_reset_commands_ = true;
              for (int i=0; i<18; ++i) {
                ecm.SetComponentData<comp::JointPositionReset>(joints_[i], {target_[i]});
                ecm.SetComponentData<comp::JointVelocityReset>(joints_[i], {0.0});
              }
              strengths_.fill(1.0);
              episode_time_ = std::chrono::duration<double>(info.simTime).count();
            }
          } else if (kind == 'C') {
            std::array<double,18> target;
            std::array<double,6> strength;
            for (double &q : target) input >> q;
            for (double &s : strength) input >> s;
            bool valid = static_cast<bool>(input);
            for(double q:target) valid = valid && std::isfinite(q);
            for(double s:strength) valid = valid && std::isfinite(s) && s>=0 && s<=1;
            if (valid) {target_=target; strengths_=strength;}
          }
          connected_ = true;
        }
      }
    }
    for (int i=0; i<18; ++i) {
      const auto *q = ecm.Component<comp::JointPosition>(joints_[i]);
      const auto *dq = ecm.Component<comp::JointVelocity>(joints_[i]);
      const double pos = q && !q->Data().empty() ? q->Data()[0] : 0;
      const double vel = dq && !dq->Data().empty() ? dq->Data()[0] : 0;
      tau_[i] = std::clamp(kp_*(target_[i]-pos)-kd_*vel, -limit_, limit_)
                * strengths_[i/3];
      ecm.SetComponentData<comp::JointForceCmd>(joints_[i], {tau_[i]});
    }
  }

  void PostUpdate(const ig::UpdateInfo &info,
                  const ig::EntityComponentManager &ecm) override {
    if (info.paused) return;
    if (report_contacts_) collectContacts(ecm);
    ++ticks_;
    if (ticks_%20 || !connected_) return;
    auto pose = ig::worldPose(base_, ecm);
    auto v = ig::Link(base_).WorldLinearVelocity(ecm).value_or(ignition::math::Vector3d::Zero);
    const auto w = ig::Link(base_).WorldAngularVelocity(ecm).value_or(ignition::math::Vector3d::Zero);
    const auto offset = pose.Rot().RotateVector(base_offset_);
    pose.Pos() += offset;
    v += w.Cross(offset);
    std::ostringstream out; out << std::setprecision(12) << "S " << sequence_ << ' '
      << (std::chrono::duration<double>(info.simTime).count()-episode_time_+.001)
      << ' ' << pose.Pos().X() << ' ' << pose.Pos().Y() << ' ' << pose.Pos().Z()
      << ' ' << pose.Rot().W() << ' ' << pose.Rot().X() << ' ' << pose.Rot().Y() << ' ' << pose.Rot().Z()
      << ' ' << v.X() << ' ' << v.Y() << ' ' << v.Z()
      << ' ' << w.X() << ' ' << w.Y() << ' ' << w.Z();
    for (auto joint:joints_) {
      const auto *q=ecm.Component<comp::JointPosition>(joint);
      out << ' ' << (q && !q->Data().empty()?q->Data()[0]:0);
    }
    for (auto joint:joints_) {
      const auto *dq=ecm.Component<comp::JointVelocity>(joint);
      out << ' ' << (dq && !dq->Data().empty()?dq->Data()[0]:0);
    }
    for (double t:tau_) out << ' ' << t;
    if (report_contacts_) {
      for (bool v : window_contacts_) out << ' ' << int(v);
      for (bool v : last_contacts_) out << ' ' << int(v);
      window_contacts_.fill(false);
    }
    const auto data=out.str();
    sendto(fd_, data.data(), data.size(), 0, reinterpret_cast<const sockaddr*>(&peer_), sizeof(peer_));
  }
 private:
  void setupContacts(ig::EntityComponentManager &ecm) {
    const std::array<std::string,6> legs{"LF","LM","LR","RF","RM","RR"};
    for (size_t i=0; i<legs.size(); ++i) {
      auto name = "tibla_"+legs[i]+"_fixed_joint_lump__end_"+legs[i]+"_collision_1";
      auto link = model_.LinkByName(ecm, "tibla_"+legs[i]);
      auto foot = ecm.EntityByComponents(comp::Collision(),comp::Name(name),comp::ParentEntity(link));
      if (!foot) throw std::runtime_error("Missing end-foot collision: "+name);
      feet_[i] = foot;
      if (!ecm.Component<comp::ContactSensorData>(foot))
        ecm.CreateComponent(foot, comp::ContactSensorData());
    }
    const std::array<std::string,2> names{"left_deck","right_deck"};
    for (size_t i=0; i<names.size(); ++i) {
      auto deck = ecm.EntityByComponents(comp::Model(),comp::Name(names[i]));
      auto link = ecm.EntityByComponents(comp::Link(),comp::Name("support"),comp::ParentEntity(deck));
      decks_[i] = ecm.EntityByComponents(comp::Collision(),comp::Name("collision"),comp::ParentEntity(link));
      if (!decks_[i]) throw std::runtime_error("Missing bridge collision: "+names[i]);
    }
    contact_entities_ready_ = true;
  }

  void collectContacts(const ig::EntityComponentManager &ecm) {
    last_contacts_.fill(false);
    for (size_t i=0; i<feet_.size(); ++i) {
      const auto &contacts = ecm.Component<comp::ContactSensorData>(feet_[i])->Data();
      for (const auto &pair : contacts.contact()) {
        const auto other = pair.collision1().id()==feet_[i] ? pair.collision2().id() : pair.collision1().id();
        if (other!=decks_[0] && other!=decks_[1]) continue;


        for (const auto &point : pair.position())
          if (std::abs(point.z())<=0.004) last_contacts_[i]=true;
      }
      window_contacts_[i] = window_contacts_[i] || last_contacts_[i];
    }
  }

  bool report_contacts_=false, contact_entities_ready_=false;
  std::array<ig::Entity,6> feet_{};
  std::array<ig::Entity,2> decks_{};
  std::array<bool,6> last_contacts_{},window_contacts_{};
  ig::Model model_{ig::kNullEntity};
  ig::Entity base_{ig::kNullEntity};
  ignition::math::Vector3d base_offset_{0,0,0};
  std::array<ig::Entity,18> joints_{};
  std::array<double,18> target_{},tau_{};
  std::array<double,6> strengths_{};
  int fd_=-1,port_=9870; long sequence_=0; uint64_t ticks_=0;
  bool connected_=false; sockaddr_in peer_{};
  bool clear_reset_commands_=false;
  std::vector<ig::Entity> reset_links_;
  std::atomic<bool> stopping_{false};
  ignition::common::SignalHandler signal_handler_;
  double kp_=5.0,kd_=.08,limit_=1.5,episode_time_=0;
};

IGNITION_ADD_PLUGIN(FaultSystem, ig::System,
  FaultSystem::ISystemConfigure, FaultSystem::ISystemPreUpdate, FaultSystem::ISystemPostUpdate)
