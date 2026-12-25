// General two-hidden-layer tanh PINN (1D/2D input, runtime width): each residual row is
// w*(a.u + ax ux + ay uy + axx uxx + ayy uyy + c3 u^3 + cb u ux - y)
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#define MW 40
typedef struct {int W,D,M,r;double iv;const double*X,*A,*y,*w;} Pb;
static inline int Pn(const Pb*p){int W=p->W;return W*p->D+W+W*W+W+W+1;}
typedef struct {double h1[MW],s1[MW],sp1[MW],spp1[MW],h1p[2][MW],h1pp[2][MW],h2[MW],s2[MW],sp2[MW],spp2[MW],z2p[2][MW],z2pp[2][MW],h2p[2][MW],h2pp[2][MW],c[5];}Ca;
#define S _Pragma("omp simd")
static void fwd(const Pb*p,const double*t,const double*x,int der,Ca*c){int W=p->W,D=p->D;const double*W1=t,*b1=t+W*D,*W2=b1+W,*b2=W2+W*W,*w3=b2+W;double z[MW];
 for(int i=0;i<W;i++){z[i]=b1[i];for(int k=0;k<D;k++)z[i]+=W1[k*W+i]*x[k];}
 S for(int i=0;i<W;i++)c->h1[i]=tanh(z[i]);
 S for(int i=0;i<W;i++){double h=c->h1[i],s=1-h*h;c->s1[i]=s;c->sp1[i]=-2*h*s;c->spp1[i]=-2*(1-3*h*h)*s;}
 for(int j=0;j<W;j++){double a=b2[j];const double*r=W2+j*W;
  _Pragma("omp simd reduction(+:a)") for(int i=0;i<W;i++)a+=r[i]*c->h1[i];z[j]=a;}
 S for(int i=0;i<W;i++)c->h2[i]=tanh(z[i]);
 double u=w3[W];for(int i=0;i<W;i++){double h=c->h2[i],s=1-h*h;c->s2[i]=s;c->sp2[i]=-2*h*s;c->spp2[i]=-2*(1-3*h*h)*s;u+=w3[i]*h;}
 c->c[0]=u;c->c[1]=c->c[2]=c->c[3]=c->c[4]=0;if(!der)return;
 for(int k=0;k<D;k++){const double*wk=W1+k*W;double*hp=c->h1p[k],*hq=c->h1pp[k],*zp=c->z2p[k],*zq=c->z2pp[k];
  S for(int i=0;i<W;i++){hp[i]=c->s1[i]*wk[i];hq[i]=c->sp1[i]*wk[i]*wk[i];}
  for(int j=0;j<W;j++){double b=0,d=0;const double*r=W2+j*W;
   _Pragma("omp simd reduction(+:b,d)") for(int i=0;i<W;i++){b+=r[i]*hp[i];d+=r[i]*hq[i];}zp[j]=b;zq[j]=d;}
  double du=0,d2=0;
  _Pragma("omp simd reduction(+:du,d2)") for(int i=0;i<W;i++){double a=c->s2[i]*zp[i],b=c->sp2[i]*zp[i]*zp[i]+c->s2[i]*zq[i];c->h2p[k][i]=a;c->h2pp[k][i]=b;du+=w3[i]*a;d2+=w3[i]*b;}
  c->c[1+k]=du;c->c[3+k]=d2;}}
static void bwd(const Pb*p,const double*t,const double*x,const Ca*c,const double*a,double*g){int W=p->W,D=p->D;const double*W1=t,*W2=t+W*D+W,*w3=W2+W*W+W;double*gW1=g,*gb1=g+W*D,*gW2=gb1+W,*gb2=gW2+W*W,*g3=gb2+W;
 double g2[MW],g2p[2][MW],g2q[2][MW],a1[MW]={0},ap[2][MW]={{0}},aq[2][MW]={{0}};int on[2];
 S for(int i=0;i<W;i++){g3[i]+=a[0]*c->h2[i];g2[i]=a[0]*w3[i]*c->s2[i];}
 g3[W]+=a[0];
 for(int k=0;k<D;k++){double b=a[1+k],d=a[3+k];on[k]=(b!=0||d!=0);if(!on[k])continue;const double*zp=c->z2p[k],*zq=c->z2pp[k];
  S for(int i=0;i<W;i++){g3[i]+=b*c->h2p[k][i]+d*c->h2pp[k][i];double qp=b*w3[i],qq=d*w3[i];g2q[k][i]=qq*c->s2[i];g2p[k][i]=qp*c->s2[i]+2*qq*c->sp2[i]*zp[i];g2[i]+=qp*c->sp2[i]*zp[i]+qq*(c->spp2[i]*zp[i]*zp[i]+c->sp2[i]*zq[i]);}}
 for(int j=0;j<W;j++){const double*r=W2+j*W;double*gr=gW2+j*W,q=g2[j];gb2[j]+=q;
  S for(int i=0;i<W;i++){gr[i]+=q*c->h1[i];a1[i]+=q*r[i];}
  for(int k=0;k<D;k++)if(on[k]){double qp=g2p[k][j],qq=g2q[k][j];const double*hp=c->h1p[k],*hq=c->h1pp[k];double*bp=ap[k],*bq=aq[k];
   S for(int i=0;i<W;i++){gr[i]+=qp*hp[i]+qq*hq[i];bp[i]+=qp*r[i];bq[i]+=qq*r[i];}}}
 double g0[MW];S for(int i=0;i<W;i++)g0[i]=a1[i]*c->s1[i];
 for(int k=0;k<D;k++)if(on[k]){const double*wk=W1+k*W;double*gk=gW1+k*W;
  S for(int i=0;i<W;i++){double v=wk[i];g0[i]+=ap[k][i]*c->sp1[i]*v+aq[k][i]*c->spp1[i]*v*v;gk[i]+=ap[k][i]*c->s1[i]+2*aq[k][i]*c->sp1[i]*v;}}
 for(int i=0;i<W;i++)gb1[i]+=g0[i];
 for(int k=0;k<D;k++){double*gk=gW1+k*W;S for(int i=0;i<W;i++)gk[i]+=g0[i]*x[k];}}
static inline double row(const Pb*p,const double*t,int m,Ca*c,double*a){const double*A=p->A+7*m;double w=p->w[m];int der=0;for(int i=1;i<7;i++)der|=(A[i]!=0&&i!=5);
 fwd(p,t,p->X+2*m,der,c);double u=c->c[0],r=-p->y[m];for(int i=0;i<5;i++){r+=A[i]*c->c[i];a[i]=w*A[i];}
 r+=A[5]*u*u*u+A[6]*u*c->c[1];a[0]+=w*(3*A[5]*u*u+A[6]*c->c[1]);a[1]+=w*A[6]*u;return w*r;}
void residual(const Pb*p,const double*t,double*r){Ca c;double a[5];for(int m=0;m<p->M;m++)r[m]=row(p,t,m,&c,a);}
void jac(const Pb*p,const double*t,double*r,double*J){int P=Pn(p);Ca c;double a[5];memset(J,0,sizeof(double)*P*p->M);for(int m=0;m<p->M;m++){r[m]=row(p,t,m,&c,a);bwd(p,t,p->X+2*m,&c,a,J+m*P);}}
double energy(const Pb*p,const double*t,double*g){int P=Pn(p);Ca c;double a[5],U=0;memset(g,0,sizeof(double)*P);for(int m=0;m<p->M;m++){double r=row(p,t,m,&c,a);U+=.5*r*r;for(int i=0;i<5;i++)a[i]*=r;bwd(p,t,p->X+2*m,&c,a,g);}
 for(int i=0;i<P;i++){U+=.5*p->iv*t[i]*t[i];g[i]+=p->iv*t[i];}return U;}
void field(const Pb*p,const double*t,const double*x,int n,double*u){Ca c;for(int i=0;i<n;i++){fwd(p,t,x+2*i,0,&c);u[i]=c.c[0];}}
void field_jac(const Pb*p,const double*t,const double*x,int n,double*J){int P=Pn(p);Ca c;double a[5]={1,0,0,0,0};memset(J,0,sizeof(double)*P*n);for(int i=0;i<n;i++){fwd(p,t,x+2*i,0,&c);bwd(p,t,x+2*i,&c,a,J+i*P);}}
typedef struct{uint64_t s[4];double sp;int has;}R;
static uint64_t sm(uint64_t*x){uint64_t z=(*x+=0x9e3779b97f4a7c15ULL);z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;z=(z^(z>>27))*0x94d049bb133111ebULL;return z^(z>>31);}
static uint64_t nx(R*r){uint64_t*s=r->s,o=((s[1]*5<<7)|(s[1]*5>>57))*9,t=s[1]<<17;s[2]^=s[0];s[3]^=s[1];s[1]^=s[2];s[0]^=s[3];s[2]^=t;s[3]=(s[3]<<45)|(s[3]>>19);return o;}
static double un(R*r){return((nx(r)>>11)+.5)*0x1.0p-53;}
static double gs(R*r){if(r->has){r->has=0;return r->sp;}double a=sqrt(-2*log(un(r))),b=6.283185307179586*un(r);r->sp=a*sin(b);r->has=1;return a*cos(b);}
// symmetric low-rank square root of the GGN covariance: sig*w + V^T((d-sig) V w)
static void half(const double*V,const double*e,int r,double sig,const double*w,double*o,int P){for(int i=0;i<P;i++)o[i]=sig*w[i];for(int k=0;k<r;k++){const double*v=V+k*P;double s=0;
  _Pragma("omp simd reduction(+:s)") for(int i=0;i<P;i++)s+=v[i]*w[i];s*=e[k];S for(int i=0;i<P;i++)o[i]+=s*v[i];}}
int hmc(const Pb*p,const double*t0,const double*V,const double*e,double sig,const double*w0,int nw,int ns,int thin,double traj,int maxl,uint64_t seed,double*out,double*stat){int P=Pn(p),rk=p->r;R r;r.has=0;for(int i=0;i<4;i++)r.s[i]=sm(&seed);
 double*b=malloc(sizeof(double)*P*8),*w=b,*g=b+P,*wn=b+2*P,*pn=b+3*P,*gn=b+4*P,*th=b+5*P,*gt=b+6*P;
 #define TH(w) {half(V,e,rk,sig,w,th,P);for(int i=0;i<P;i++)th[i]+=t0[i];}
 memcpy(w,w0,sizeof(double)*P);TH(w);double U=energy(p,th,gt);half(V,e,rk,sig,gt,g,P);
 double eps=.003,mu=log(.1),hb=0,leb=0,accs=0;int k=0,div=0;double leaps=0;
 for(int it=0;it<nw+ns;it++){double q0=eps*(.8+.4*un(&r));int nl=(int)ceil(traj*(.7+.6*un(&r))/q0);if(nl<1)nl=1;if(nl>maxl)nl=maxl;leaps+=nl;double K=0;for(int i=0;i<P;i++){pn[i]=gs(&r);K+=.5*pn[i]*pn[i];}double H0=U+K,Un=U;int dv=0;
  for(int i=0;i<P;i++){wn[i]=w[i];pn[i]-=.5*q0*g[i];}
  for(int l=0;l<nl;l++){S for(int i=0;i<P;i++)wn[i]+=q0*pn[i];TH(wn);Un=energy(p,th,gt);half(V,e,rk,sig,gt,gn,P);if(!(Un-H0<1000)){dv=1;break;}double q=(l<nl-1)?q0:.5*q0;S for(int i=0;i<P;i++)pn[i]-=q*gn[i];}
  double acc=0;if(!dv){K=0;for(int i=0;i<P;i++)K+=.5*pn[i]*pn[i];double dH=Un+K-H0;acc=dH<0?1:(dH<700?exp(-dH):0);}else if(it>=nw)div++;
  if(un(&r)<acc){memcpy(w,wn,sizeof(double)*P);memcpy(g,gn,sizeof(double)*P);U=Un;}
  if(it<nw){double m=it+1;hb=(1-1/(m+10))*hb+(.85-acc)/(m+10);double le=mu-sqrt(m)/.05*hb,et=pow(m,-.75);leb=et*le+(1-et)*leb;eps=exp(le);if(eps>.5)eps=.5;if(it==nw-1)eps=exp(leb);}
  else{accs+=acc;if((it-nw)%thin==0){TH(w);memcpy(out+(size_t)k*P,th,sizeof(double)*P);k++;}}}
 stat[0]=accs/ns;stat[1]=eps;stat[2]=div;stat[3]=leaps/(nw+ns);free(b);return k;}
