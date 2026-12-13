// One double-precision RK4 trajectory per thread. No host calls in the time loop.
#ifdef __CUDACC__
#define FN __device__ inline
#define ENTRY extern "C" __global__
#else
#include <cmath>
using namespace std;
#define FN inline
#define ENTRY extern "C"
#endif

struct Axle {
    double mr, prog, cosine, k, cubic, helper, gap, jounce, rebound, stop, exponent, friction, friction_v;
    double smooth, comp, knee_c, ratio_c, reb, knee_r, ratio_r;
    double kt, ct, radius, rr, nominal, mu, sens, ca, ck, cx, ex, cy, ey;
    double width, pressure, modulus;
};
struct Params {
    double B[4][7], bar[2][7], stiffness[2], mass[7], f0[4];
    Axle ax[2];
    double soil, n, cohesion, tangent, shear, kp;
    double xy[4][2], inertia[4], rc[2], total, iz, pitch, roll, bias, kp_speed, speed;
};
static_assert(sizeof(Params)==154*sizeof(double), "parameter layout");

FN double clamp_d(double x,double a,double b){ return fmin(b,fmax(a,x)); }
FN double softplus(double x,double s){ return fmax(x,0.)+s*log1p(exp(-fabs(x)/s)); }
FN double force(const Axle& a,double j,double dj){
    double mr=fmax(.15,(a.mr+a.prog*j)*a.cosine);
    double d=a.cosine*(a.mr*j+.5*a.prog*j*j), v=mr*dj;
    double f=a.k*d+a.cubic*d*d*d+fmax(0.,a.helper)*fmax(0.,d-a.gap);
    if(d>a.jounce) f+=a.stop*pow(d-a.jounce,a.exponent);
    if(-d>a.rebound) f-=a.stop*pow(-d-a.rebound,a.exponent);
    if(a.friction>0.) f+=a.friction*tanh(v/a.friction_v);
    double knee=v>=0?a.knee_c:a.knee_r, c=v>=0?a.comp:a.reb, ratio=v>=0?a.ratio_c:a.ratio_r;
    double u=fabs(v), low=u-softplus(u-knee,a.smooth)+softplus(-knee,a.smooth);
    return mr*(f+(v>=0?1.:-1.)*(c*low+c*ratio*fmax(0.,u-low)));
}
FN double magic(double s,double c,double e,double peak){
    double b=s/c;
    return peak*sin(c*atan(b-e*(b-atan(b))));
}
FN void planar(const Params& p,const Axle& a,double f,double slip,double alpha,
               double& fx,double& fy,double& drag){
    fx=fy=drag=0.;
    if(f<=0.) return;
    if(!p.soil){
        double df=(f-a.nominal)/a.nominal;
        double peak=fmax(1e-8,a.mu*clamp_d(1.-a.sens*df,.45,1.30)*f);
        double ca=a.ca*sin(2.*atan(f/(1.8*a.nominal)));
        double ck=a.ck*f*clamp_d(1.-.08*df,.6,1.2);
        double sx=fmax(1e-6,ck)*slip/peak, sy=fmax(1e-6,ca)*tan(clamp_d(alpha,-1.35,1.35))/peak;
        double s=hypot(sx,sy);
        fx=sx/fmax(s,1e-9)*magic(s,a.cx,a.ex,peak);
        fy=-sy/fmax(s,1e-9)*magic(s,a.cy,a.ey,peak);
        drag=a.rr*f;
        return;
    }
    if(f<=1e-3) return;
    double D=2.*a.radius, b=a.width, k=a.modulus, n=p.n;
    double shape=fmax(.35,(3.-fmin(n,2.2))/3.);
    double z=fmin(.42*D,pow(f/(b*k*sqrt(D)*shape),1./(n+.5)));
    bool flex=k*pow(z,n)>a.pressure;
    if(flex) z=fmin(.40*D,pow(a.pressure/k,1./n));
    double length=sqrt(fmax(0.,D*z-z*z));
    drag=b/(n+1.)*k*pow(z,n+1.);
    if(flex){
        double flat=fmax(0.,f-.55*b*a.pressure*length)/(b*a.pressure);
        length+=flat;
        double dt=fmin(.30*a.radius,flat*flat/(4.*D)+f/(3.*a.kt));
        drag+=f*(a.rr+.035*dt/fmax(a.radius,.1));
    } else drag+=.4*f*a.rr;
    // Trapezoidal Janosi-Hanamoto integral. Accumulate pressure and cohesion separately.
    double dx=fmax(length,1e-4)/31., area=0., cx=0.,cy=0.,px=0.,py=0.;
    double lateral=tan(clamp_d(alpha,-1.2,1.2));
    for(int i=0;i<32;i++){
        double x=i*dx,w=(i==0||i==31?.5:1.)*b*dx;
        double r=(length-x)/fmax(length,1e-5);
        double raw=flex?clamp_d(x/fmax(.30*length,1e-5),0.,1.):k*pow(fmax(0.,z*(1.-r*r)),n);
        double jx=slip*x,jy=lateral*x,j=hypot(jx,jy);
        double gain=w*(1.-exp(-j/p.shear))/fmax(j,1e-9);
        area+=w*raw; cx+=gain*jx; cy+=gain*jy; px+=gain*jx*raw; py+=gain*jy*raw;
    }
    double scale=f/fmax(area,1e-6)*p.tangent;
    fx=p.cohesion*cx+scale*px;
    fy=-p.cohesion*cy-scale*py;
    if(fabs(alpha)>1e-6) fy-=copysign(1.,alpha)*1.5*p.kp*p.cohesion*z*fmax(length,.02)*sin(fmin(fabs(alpha),1.2));
}

// Vertical state in slots 6..19 in both modes. J-turn adds pose and wheel spin.
template<bool turn>
FN double rhs(const Params& p,const double* x,const double* road,double* dx){
    const double *q=x+6,*v=x+13;
    double force_q[7]={}, fz[4], fx=0., fy=0., mz=0.;
    for(int i=0;i<4;i++){
        const Axle& a=p.ax[i/2];
        double j=0.,dj=0.;
        for(int k=0;k<7;k++){ j+=p.B[i][k]*q[k]; dj+=p.B[i][k]*v[k]; }
        double spring=force(a,j,dj);
        for(int k=0;k<7;k++) force_q[k]-=p.B[i][k]*spring;
        double d=p.f0[i]/a.kt+((turn?0.:road[i])-q[i+3]);
        double dv=(turn?0.:road[4+i])-v[i+3];
        fz[i]=d>0.?fmax(0.,a.kt*d+a.ct*dv):0.;
        force_q[3+i]+=fz[i]-p.f0[i];
        if(turn){
            double radius=fmax(.08,a.radius-.33*fmax(0.,d));
            double cx=p.xy[i][0],cy=p.xy[i][1],u=x[3]-x[5]*cy,w=x[4]+x[5]*cx;
            double c=i<2?road[2*i]:1.,s=i<2?road[2*i+1]:0.;
            double vx=u*c+w*s,vy=-u*s+w*c,spin=x[20+i]*radius;
            double slip=(spin-vx)/fmax(.35,fmax(fabs(vx),fabs(spin)));
            double alpha=atan2(vy,fmax(fabs(vx),.35)),tread,lat,drag;
            planar(p,a,fz[i],slip,alpha,tread,lat,drag);
            double net=tread-drag*tanh(vx/.15),bx=net*c-lat*s,by=net*s+lat*c;
            fx+=bx; fy+=by; mz+=cx*by-cy*bx;
            double drive=.5*(i<2?p.bias:1.-p.bias)*p.kp_speed*(p.speed-x[3]);
            dx[20+i]=(drive-radius*tread)/p.inertia[i];
        }
    }
    for(int a=0;a<2;a++){
        double roll=0.;
        for(int k=0;k<7;k++) roll+=q[k]*p.bar[a][k];
        for(int k=0;k<7;k++) force_q[k]-=p.stiffness[a]*roll*p.bar[a][k];
    }
    if(turn){
        double ax=(fx-.735*x[3]*fabs(x[3]))/p.total,ay=fy/p.total;
        dx[0]=x[3]*cos(x[2])-x[4]*sin(x[2]);
        dx[1]=x[3]*sin(x[2])+x[4]*cos(x[2]);
        dx[2]=x[5]; dx[3]=ax+x[4]*x[5]; dx[4]=ay-x[3]*x[5]; dx[5]=mz/p.iz;
        force_q[1]-=p.mass[0]*ax*p.pitch;
        force_q[2]+=p.mass[0]*p.roll*(ay*cos(q[2])+9.80665*sin(q[2]));
        for(int i=0;i<4;i++) force_q[3+i]+=(i%2?-1.:1.)*p.rc[i/2]*ay;
    }
    for(int k=0;k<7;k++){ dx[6+k]=v[k]; dx[13+k]=force_q[k]/p.mass[k]; }
    double left=fz[0]+fz[2],right=fz[1]+fz[3];
    return fabs(right-left)/fmax(1.,left+right);
}

template<bool turn>
FN void integrate(const Params& p,const double* initial,const double* input,const double* time,
                  double* output,int n,int batch,int id){
    double x[24]={},tmp[24]={},a[24],b[24],c[24],d[24];
    const int first=turn?0:6,last=turn?24:20;
    for(int j=first;j<last;j++) x[j]=initial[j];
    for(int i=0;i<n;i++){
        const double* r=input+2*i*8*batch;
        double ltr=rhs<turn>(p,x,r,a);
        double* row=output+i*15*batch;
        if(turn){ row[0]=x[5]; row[batch]=x[8]; row[2*batch]=ltr; }
        else for(int j=0;j<14;j++) row[j*batch]=x[6+j];
        if(i+1==n) break;
        double h=time[i+1]-time[i];
        for(int j=first;j<last;j++) tmp[j]=x[j]+.5*h*a[j];
        rhs<turn>(p,tmp,r+8*batch,b);
        for(int j=first;j<last;j++) tmp[j]=x[j]+.5*h*b[j];
        rhs<turn>(p,tmp,r+8*batch,c);
        for(int j=first;j<last;j++) tmp[j]=x[j]+h*c[j];
        rhs<turn>(p,tmp,r+16*batch,d);
        for(int j=first;j<last;j++) x[j]+=(h/6.)*(a[j]+2.*b[j]+2.*c[j]+d[j]);
    }
}

ENTRY void solve(const Params* params,const double* initial,const double* input,const double* time,
                 double* output,int n,int batch,int turn){
#ifdef __CUDACC__
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=batch) return;
#else
    for(int id=0;id<batch;id++)
#endif
    {
        if(turn) integrate<true>(params[id],initial+24*id,input+8*id,time,output+id,n,batch,id);
        else integrate<false>(params[id],initial+24*id,input+8*id,time,output+id,n,batch,id);
    }
}
