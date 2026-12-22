"""World-coordinate R3 viewer with explicit support and frame provenance."""
from pathlib import Path
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def write_viewer(vol,path,synthetic=True,max_points=20000):
    sp,org=np.array(vol.spacing),np.array(vol.origin_xyz)
    y,v,ls,vs=vol.labels,vol.intensity,vol.label_status,vol.intensity_status
    fig=go.Figure()
    def samples(mask):
        a=np.argwhere(mask)
        if len(a)>max_points:
            a=a[np.linspace(0,len(a)-1,max_points,dtype=int)]
        return tuple(a.T),a[:,::-1]*sp[::-1]+org
    for status,name,symbol in ((1,'bin direto','circle'),(2,'suporte distribuído','diamond')):
        ix,xyz=samples((y==1)&(vs==status))
        meta=np.column_stack((v[ix],vol.frame_count[ix],vol.agreement[ix],vol.source_frame[ix]))
        fig.add_trace(go.Scatter3d(x=xyz[:,0],y=xyz[:,1],z=xyz[:,2],mode='markers',name='Córtex | '+name,
            marker=dict(size=3,symbol=symbol,color=v[ix],coloraxis='coloraxis',opacity=.85),customdata=meta,
            hovertemplate='X %{x:.1f} Y %{y:.1f} Z %{z:.1f} mm<br>Brilho %{customdata[0]:.3f}<br>Quadros %{customdata[1]:.0f}<br>Concordância %{customdata[2]:.2f}<br>Quadro dominante do rótulo %{customdata[3]:.0f}<extra>%{fullData.name}</extra>'))
    for mask,name,color,visible in (((y==1)&(vs==0),'Córtex | brilho desconhecido','#999999',True),
            (y==2,'Medula','#547baa','legendonly'),(y==3,'CEC','#b48ac4','legendonly')):
        _,xyz=samples(mask)
        fig.add_trace(go.Scatter3d(x=xyz[:,0],y=xyz[:,1],z=xyz[:,2],mode='markers',name=name,
            marker=dict(size=2.5,color=color,opacity=.5),visible=visible))
    fig.update_layout(title='R3 | distribuição cortical no volume',height=660,scene=dict(aspectmode='data',
        xaxis_title='X (mm)',yaxis_title='Y (mm)',zaxis_title='Z (mm)'),coloraxis=dict(colorscale='Viridis',cmin=0,cmax=1,
        colorbar=dict(title='Brilho (0–1)')),margin=dict(l=0,r=0,t=50,b=0),legend=dict(orientation='h',y=-.05))
    slices=make_subplots(rows=1,cols=3,subplot_titles=['Intensidade','Rótulos','Suporte de intensidade'])
    label_scale=[[0,'#202020'],[1/6,'#202020'],[1/6,'#e0ae72'],[.5,'#e0ae72'],[.5,'#779ac2'],[5/6,'#779ac2'],[5/6,'#b48ac4'],[1,'#b48ac4']]
    status_scale=[[0,'#999999'],[.25,'#999999'],[.25,'#318b62'],[.75,'#318b62'],[.75,'#e6ac52'],[1,'#e6ac52']]
    def arrays(z): return [v[z],np.where(ls[z]>0,y[z],np.nan),vs[z]]
    x=org[0]+np.arange(y.shape[2])*sp[2]; yy=org[1]+np.arange(y.shape[1])*sp[1]; z0=y.shape[0]//2
    for j,(a,cs,top) in enumerate(zip(arrays(z0),('Gray',label_scale,status_scale),(1,3,2)),1):
        slices.add_trace(go.Heatmap(z=a,x=x,y=yy,zmin=0,zmax=top,colorscale=cs,showscale=False,hoverongaps=False),row=1,col=j)
        slices.update_yaxes(autorange='reversed',scaleanchor='x' if j==1 else 'x'+str(j),row=1,col=j)
    zs=sorted(set(np.linspace(0,y.shape[0]-1,min(64,y.shape[0]),dtype=int).tolist()+[z0]))
    slices.update_layout(height=430,title='Cortes virtuais Z | coordenadas em mm',plot_bgcolor='#999999',
        sliders=[dict(active=zs.index(z0),currentvalue=dict(prefix='Z (mm): '),steps=[
            dict(method='restyle',args=[{'z':arrays(z)}],label=f'{org[2]+z*sp[0]:.2f}') for z in zs])])
    scope='Phantom sintético; não é ultrassom de paciente.' if synthetic else 'Sequência importada; calibração declarada, não validada clinicamente.'
    head='<!doctype html><html lang="pt-BR"><meta charset="utf-8"><title>R3 | Rim 3D</title><style>body{font:16px system-ui;max-width:1250px;margin:24px auto;padding:0 16px;color:#172333}p{line-height:1.5}</style><body><h1>AC-MoE | R3</h1><p><strong>'+scope+'</strong> Rotacione, aproxime e use a legenda. Os pontos são voxels amostrados; não constituem uma superfície fechada. Brilho em escala fixa de 0 a 1, não medida de fibrose. O quadro dominante é o maior contribuinte para o rótulo, não necessariamente para a intensidade.</p>'
    html=head+fig.to_html(full_html=False,include_plotlyjs=True)+slices.to_html(full_html=False,include_plotlyjs=False)
    Path(path).write_text(html+'<p>Suporte: verde = bin direto; amarelo = distribuído; cinza = desconhecido. Bin direto não implica medição no centro exato do voxel. Rótulos: ocre = córtex; azul = medula; roxo = CEC. A concordância é a fração dos votos do rótulo vencedor, não confiança clínica.</p></body></html>',encoding='utf-8')
