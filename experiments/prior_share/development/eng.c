// Fast 1-16-16-1 tanh PINN: residuals, Jacobians, HMC, Levenberg-Marquardt retraction.
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#define W 16
#define NN 321
typedef struct { int kind; int ni,nb,no; int inv; double nu, sp,sb,sy,sprior,eta0,eta_sd; 
  const double *xi,*f,*xb,*xo,*yo; } Prob; // kind 0 poisson, 1 burgers
static inline int Pn(const Prob*p){return NN+p->inv;}
static inline int Mn(const Prob*p){return p->ni+p->nb+p->no;}
typedef struct {double h1[W],s1[W],sp1[W],spp1[W],h1p[W],h1pp[W],h2[W],s2[W],sp2[W],spp2[W],z2p[W],z2pp[W],h2p[W],h2pp[W];double u,du,d2u;} Ca;
static void fwd(const double*t,double x,int der,Ca*c){
  const double*W1=t,*b1=t+W,*W2=t+2*W,*b2=W2+W*W,*w3=b2+W; double b3=w3[W];
  double z[W];
  #pragma omp simd
  for(int i=0;i<W;i++) z[i]=W1[i]*x+b1[i];
  #pragma omp simd
  for(int i=0;i<W;i++) c->h1[i]=tanh(z[i]);
  #pragma omp simd
  for(int i=0;i<W;i++){double h=c->h1[i],s=1-h*h;c->s1[i]=s;c->sp1[i]=-2*h*s;c->spp1[i]=-2*(1-3*h*h)*s;c->h1p[i]=s*W1[i];c->h1pp[i]=c->sp1[i]*W1[i]*W1[i];}
  for(int j=0;j<W;j++){double a=b2[j],b=0,d=0;const double*r=W2+j*W;
    #pragma omp simd reduction(+:a,b,d)
    for(int i=0;i<W;i++){a+=r[i]*c->h1[i];b+=r[i]*c->h1p[i];d+=r[i]*c->h1pp[i];}
    z[j]=a;c->z2p[j]=b;c->z2pp[j]=d;}
  #pragma omp simd
  for(int i=0;i<W;i++) c->h2[i]=tanh(z[i]);
  double u=b3,du=0,d2=0;
  #pragma omp simd reduction(+:u,du,d2)
  for(int i=0;i<W;i++){double h=c->h2[i],s=1-h*h;c->s2[i]=s;c->sp2[i]=-2*h*s;c->spp2[i]=-2*(1-3*h*h)*s;
    c->h2p[i]=s*c->z2p[i];c->h2pp[i]=c->sp2[i]*c->z2p[i]*c->z2p[i]+s*c->z2pp[i];
    u+=w3[i]*h;du+=w3[i]*c->h2p[i];d2+=w3[i]*c->h2pp[i];}
  c->u=u;c->du=du;c->d2u=d2;}
// accumulate g += d/dtheta (a*u + b*u' + d*u'')
static void bwd(const double*t,double x,const Ca*c,double a,double b,double d,double*g){
  const double*W1=t,*W2=t+2*W,*w3=W2+W*W+W; double*gW1=g,*gb1=g+W,*gW2=g+2*W,*gb2=gW2+W*W,*gw3=gb2+W;
  double g2[W],g2p[W],g2pp[W],a1[W]={0},a1p[W]={0},a1pp[W]={0};
  #pragma omp simd
  for(int i=0;i<W;i++){gw3[i]+=a*c->h2[i]+b*c->h2p[i]+d*c->h2pp[i];
    double q=a*w3[i],qp=b*w3[i],qpp=d*w3[i];
    g2pp[i]=qpp*c->s2[i]; g2p[i]=qp*c->s2[i]+qpp*2*c->sp2[i]*c->z2p[i];
    g2[i]=q*c->s2[i]+qp*c->sp2[i]*c->z2p[i]+qpp*(c->spp2[i]*c->z2p[i]*c->z2p[i]+c->sp2[i]*c->z2pp[i]);
    gb2[i]+=g2[i];}
  gw3[W]+=a;
  for(int j=0;j<W;j++){const double*r=W2+j*W;double*gr=gW2+j*W;double q=g2[j],qp=g2p[j],qpp=g2pp[j];
    #pragma omp simd
    for(int i=0;i<W;i++){gr[i]+=q*c->h1[i]+qp*c->h1p[i]+qpp*c->h1pp[i];a1[i]+=q*r[i];a1p[i]+=qp*r[i];a1pp[i]+=qpp*r[i];}}
  #pragma omp simd
  for(int i=0;i<W;i++){double z1p=W1[i];
    double gp=a1p[i]*c->s1[i]+a1pp[i]*2*c->sp1[i]*z1p;
    double g0=a1[i]*c->s1[i]+a1p[i]*c->sp1[i]*z1p+a1pp[i]*c->spp1[i]*z1p*z1p;
    gb1[i]+=g0;gW1[i]+=g0*x+gp;}}
static inline double resid1(const Prob*p,const double*t,int m,Ca*c,double*xo,double*a,double*b,double*d,double*e){
  *e=0; if(m<p->ni){double x=p->xi[m];*xo=x;fwd(t,x,1,c);double w=1/p->sp;
     if(p->kind==0){*a=0;*b=0;*d=-w;return(-c->d2u-p->f[m])*w;}
     double nu=p->inv?exp(t[NN]):p->nu;*a=c->du*w;*b=c->u*w;*d=-nu*w;if(p->inv)*e=-nu*c->d2u*w;
     return(-nu*c->d2u+c->u*c->du-p->f[m])*w;}
  m-=p->ni; double x,y=0,w; if(m<p->nb){x=p->xb[m];w=1/p->sb;}else{m-=p->nb;x=p->xo[m];y=p->yo[m];w=1/p->sy;}
  *xo=x;fwd(t,x,1,c);*a=w;*b=0;*d=0;return(c->u-y)*w;}
void residual(const Prob*p,const double*t,double*r){Ca c;double x,a,b,d,e;for(int m=0;m<Mn(p);m++)r[m]=resid1(p,t,m,&c,&x,&a,&b,&d,&e);}
void jac(const Prob*p,const double*t,double*r,double*J){int P=Pn(p);Ca c;double x,a,b,d,e;memset(J,0,sizeof(double)*P*Mn(p));
  for(int m=0;m<Mn(p);m++){r[m]=resid1(p,t,m,&c,&x,&a,&b,&d,&e);bwd(t,x,&c,a,b,d,J+m*P);if(p->inv)J[m*P+NN]=e;}}
double energy(const Prob*p,const double*t,double*g){int P=Pn(p);Ca c;double x,a,b,d,e,U=0;memset(g,0,sizeof(double)*P);
  for(int m=0;m<Mn(p);m++){double r=resid1(p,t,m,&c,&x,&a,&b,&d,&e);U+=.5*r*r;bwd(t,x,&c,a*r,b*r,d*r,g);if(p->inv)g[NN]+=e*r;}
  double iv=1/(p->sprior*p->sprior);for(int i=0;i<NN;i++){U+=.5*iv*t[i]*t[i];g[i]+=iv*t[i];}
  if(p->inv){double q=(t[NN]-p->eta0)/p->eta_sd;U+=.5*q*q;g[NN]+=q/p->eta_sd;}return U;}
void field(const double*t,const double*x,int n,double*u){Ca c;for(int i=0;i<n;i++){fwd(t,x[i],0,&c);u[i]=c.u;}}
void field_jac(const double*t,const double*x,int n,int ord,int P,double*J){Ca c;memset(J,0,sizeof(double)*P*n);
  for(int i=0;i<n;i++){fwd(t,x[i],1,&c);bwd(t,x[i],&c,ord==0,ord==1,ord==2,J+i*P);}}
// rng
typedef struct{uint64_t s[4];double sp;int has;}R;
static uint64_t sm(uint64_t*x){uint64_t z=(*x+=0x9e3779b97f4a7c15ULL);z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;z=(z^(z>>27))*0x94d049bb133111ebULL;return z^(z>>31);}
static void seedr(R*r,uint64_t s){for(int i=0;i<4;i++)r->s[i]=sm(&s);r->has=0;}
static uint64_t nx(R*r){uint64_t*s=r->s,o=((s[1]*5<<7)|(s[1]*5>>57))*9,t=s[1]<<17;s[2]^=s[0];s[3]^=s[1];s[1]^=s[2];s[0]^=s[3];s[2]^=t;s[3]=(s[3]<<45)|(s[3]>>19);return o;}
static double un(R*r){return((nx(r)>>11)+.5)*0x1.0p-53;}
static double gs(R*r){if(r->has){r->has=0;return r->sp;}double a=sqrt(-2*log(un(r))),b=6.283185307179586*un(r);r->sp=a*sin(b);r->has=1;return a*cos(b);}
static void lmul(const double*L,const double*w,const double*t0,double*t,int P){for(int i=0;i<P;i++){double s=t0[i];const double*l=L+i*P;
  #pragma omp simd reduction(+:s)
  for(int j=0;j<=i;j++)s+=l[j]*w[j];t[i]=s;}}
static void ltmul(const double*L,const double*g,double*o,int P){memset(o,0,sizeof(double)*P);for(int i=0;i<P;i++){double q=g[i];const double*l=L+i*P;
  #pragma omp simd
  for(int j=0;j<=i;j++)o[j]+=l[j]*q;}}
// HMC in theta = t0 + L w. Same algorithm as repository (dual averaging, jittered step, fixed trajectory length), longer chains.
int hmc(const Prob*p,const double*t0,const double*L,const double*w0,int nw,int ns,int thin,double traj,int maxl,uint64_t seed,double*out,double*stat){
  int P=Pn(p);R r;seedr(&r,seed);double*b=malloc(sizeof(double)*P*8);double*w=b,*g=b+P,*wn=b+2*P,*pn=b+3*P,*gn=b+4*P,*th=b+5*P,*gt=b+6*P;
  memcpy(w,w0,sizeof(double)*P);lmul(L,w,t0,th,P);double U=energy(p,th,gt);ltmul(L,gt,g,P);
  double eps=.003,mu=log(10*.01),hb=0,leb=0,accs=0;int k=0,div=0;
  for(int it=0;it<nw+ns;it++){double e=eps*(.9+.2*un(&r));int nl=(int)ceil(traj/e);if(nl<1)nl=1;if(nl>maxl)nl=maxl;
    double K=0;for(int i=0;i<P;i++){pn[i]=gs(&r);K+=.5*pn[i]*pn[i];}double H0=U+K,Un=U;int dv=0;
    for(int i=0;i<P;i++){wn[i]=w[i];pn[i]-=.5*e*g[i];}
    for(int l=0;l<nl;l++){for(int i=0;i<P;i++)wn[i]+=e*pn[i];lmul(L,wn,t0,th,P);Un=energy(p,th,gt);ltmul(L,gt,gn,P);
      if(!isfinite(Un)||Un-H0>1000){dv=1;break;}double q=(l<nl-1)?e:.5*e;for(int i=0;i<P;i++)pn[i]-=q*gn[i];}
    double acc=0;if(!dv){K=0;for(int i=0;i<P;i++)K+=.5*pn[i]*pn[i];double dH=Un+K-H0;acc=isfinite(dH)?exp(fmin(0,-dH)):0;}else if(it>=nw)div++;
    if(un(&r)<acc){memcpy(w,wn,sizeof(double)*P);memcpy(g,gn,sizeof(double)*P);U=Un;}
    if(it<nw){double m=it+1;hb=(1-1/(m+10))*hb+(.8-acc)/(m+10);double le=mu-sqrt(m)/.05*hb;double et=pow(m,-.75);leb=et*le+(1-et)*leb;eps=exp(le);if(eps>.5)eps=.5;if(it==nw-1)eps=exp(leb);}
    else{accs+=acc;if((it-nw)%thin==0){lmul(L,w,t0,out+(size_t)k*P,P);k++;}}}
  stat[0]=accs/ns;stat[1]=eps;stat[2]=div;free(b);return k;}
static int chol_solve(double*A,double*b,int n){for(int j=0;j<n;j++){double*Aj=A+j*n;double s=Aj[j];for(int k=0;k<j;k++)s-=Aj[k]*Aj[k];if(!(s>0))return 1;double d=sqrt(s);Aj[j]=d;
   for(int i=j+1;i<n;i++){double*Ai=A+i*n;double q=Ai[j];
     #pragma omp simd reduction(-:q)
     for(int k=0;k<j;k++)q-=Ai[k]*Aj[k];Ai[j]=q/d;}}
  for(int i=0;i<n;i++){double q=b[i];for(int k=0;k<i;k++)q-=A[i*n+k]*b[k];b[i]=q/A[i*n+i];}
  for(int i=n-1;i>=0;i--){double q=b[i];for(int k=i+1;k<n;k++)q-=A[k*n+i]*b[k];b[i]=q/A[i*n+i];}return 0;}
static double *WS;static int WSn;
static double lm(const Prob*p,double*t,const double*tg,int it,double tol,double mus,double up,double floor_mu,int*nj){
  int P=Pn(p),M=Mn(p);double*J=WS,*G=J+M*P,*r=G+M*M,*v=r+M,*c=v+M;residual(p,t,r);double n=0;for(int i=0;i<M;i++){r[i]-=tg[i];n+=r[i]*r[i];}
  for(int k=0;k<it;k++){if(n/M<tol)break;jac(p,t,v,J);(*nj)++;double tr=0;
    for(int i=0;i<M;i++)for(int j=0;j<=i;j++){double s=0;const double*a=J+i*P,*b=J+j*P;
      #pragma omp simd reduction(+:s)
      for(int q=0;q<P;q++)s+=a[q]*b[q];G[i*M+j]=s;if(i==j)tr+=s;}
    double mu=mus*tr/M;for(int i=0;i<M;i++){G[i*M+i]+=mu;v[i]=r[i];}
    if(chol_solve(G,v,M)){mus*=up;continue;}
    memcpy(c,t,sizeof(double)*P);for(int i=0;i<M;i++){double q=v[i];const double*a=J+i*P;for(int j=0;j<P;j++)c[j]-=q*a[j];}
    residual(p,c,v);double m=0;for(int i=0;i<M;i++){v[i]-=tg[i];m+=v[i]*v[i];}
    if(m<n){memcpy(t,c,sizeof(double)*P);memcpy(r,v,sizeof(double)*M);n=m;mus=fmax(mus/10,floor_mu);}else mus*=up;}
  return n/M;}
// mode 0: single jump, `iters` LM steps; mode 1: homotopy (repository schedule)
double retract(const Prob*p,const double*ts,const double*rs,const double*jd,const double*de,int mode,int iters,double tol,double*t,int*nj){
  int P=Pn(p),M=Mn(p);if(!WS){WS=malloc(sizeof(double)*(300*NN+300*300+3000+3*NN)*2);}
  double tg[400];*nj=0;
  if(mode==0){for(int i=0;i<P;i++)t[i]=ts[i]+de[i];for(int i=0;i<M;i++)tg[i]=rs[i]+jd[i];return lm(p,t,tg,iters,tol,1e-8,100,1e-12,nj);}
  memcpy(t,ts,sizeof(double)*P);double s=0,dt=1./6,md=1./32,last=0;double c[NN+1];
  while(s<1-1e-12){double h=fmin(dt,1-s),sn=s+h;for(int i=0;i<P;i++)c[i]=t[i]+h*de[i];for(int i=0;i<M;i++)tg[i]=rs[i]+sn*jd[i];
    double q=lm(p,c,tg,iters,tol,1e-7,50,1e-12,nj);
    if(q<=.25||h<=md){memcpy(t,c,sizeof(double)*P);s=sn;last=q;if(q<1e-2)dt=fmin(dt*1.5,1./6);}else dt=fmax(h*.5,md);}
  return last;}
