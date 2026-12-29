
#include <iomanip>
#include <iostream>
#include <imu_filter_madgwick/imu_filter.h>

int main() {
    double w, x, y, z, gain;
    if (!(std::cin >> w >> x >> y >> z >> gain)) return 1;
    ImuFilter filter;
    filter.setWorldFrame(WorldFrame::ENU);
    filter.setAlgorithmGain(gain);
    filter.setDriftBiasGain(0.);
    filter.setOrientation(w,x,y,z);
    double dt, ax, ay, az, gx, gy, gz;
    std::cout << std::setprecision(12);
    while (std::cin >> dt >> ax >> ay >> az >> gx >> gy >> gz) {
        if (dt > 0.) filter.madgwickAHRSupdateIMU(gx, gy, gz, ax, ay, az, dt);
        filter.getOrientation(w,x,y,z);
        std::cout << x << ' ' << y << ' ' << z << ' ' << w << '\n';
    }
    return std::cin.eof() ? 0 : 1;
}
