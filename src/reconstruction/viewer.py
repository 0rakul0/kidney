"""Offline Plotly viewer. No invented intensities in unknown regions."""
from pathlib import Path
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from .volume import ACQUIRED, INTERPOLATED


def write_viewer(volume, path, max_points=18000):
    labels,v,ls,vs=volume.labels,volume.intensity,volume.label_status,volume.intensity_status
    spacing=volume.spacing
    scene=go.Figure()
    def points(mask):
        coords=np.argwhere(mask)
        if len(coords)>max_points:
            coords=coords[np.linspace(0,len(coords)-1,max_points,dtype=int)]
        z,y,x=coords.T
        return (x*spacing[2],y*spacing[1],z*spacing[0]),(z,y,x)
    for status,name,symbol in ((ACQUIRED,'adquirido','circle'),(INTERPOLATED,'interpolado','diamond')):
        xyz,idx=points((labels==1)&(vs==status))
        scene.add_trace(go.Scatter3d(x=xyz[0],y=xyz[1],z=xyz[2],mode='markers',
            name='Córtex | '+name,marker=dict(size=3,symbol=symbol,color=v[idx],coloraxis='coloraxis',opacity=.85),
            customdata=v[idx],hovertemplate='x=%{x:.1f} mm<br>y=%{y:.1f} mm<br>z=%{z:.1f} mm<br>Brilho=%{customdata:.3f}<extra>%{fullData.name}</extra>'))
    for c,name,color in ((1,'Córtex | brilho desconhecido','#999999'),(2,'Medula','#456fbb'),(3,'CEC','#c28a45')):
        mask=(labels==c)&(ls>0)
        if c==1:
            mask &= vs==0
        xyz,_=points(mask)
        scene.add_trace(go.Scatter3d(x=xyz[0],y=xyz[1],z=xyz[2],mode='markers',name=name,
            marker=dict(size=2.5,color=color,opacity=.5),visible=True if c==1 else 'legendonly'))
    scene.update_layout(title='R1 | Rim 3D sintético — pontos corticais',height=670,
        scene=dict(aspectmode='data',xaxis_title='X (mm)',yaxis_title='Y (mm)',zaxis_title='Z (mm)'),
        coloraxis=dict(colorscale='Viridis',cmin=0,cmax=1,colorbar=dict(title='Brilho sintético')),
        margin=dict(l=0,r=0,b=0,t=55),legend=dict(orientation='h',y=-.03))
    # One slider switches all panels to the same native z plane.
    slices=make_subplots(rows=1,cols=3,subplot_titles=['Intensidade','Estruturas','Cobertura de intensidade'])
    z0=labels.shape[0]//2
    label_colors=[[0,'#202020'],[.2499,'#202020'],[.25,'#e0ae72'],[.4999,'#e0ae72'],[.5,'#779ac2'],[.7499,'#779ac2'],[.75,'#b48ac4'],[1,'#b48ac4']]
    cover_colors=[[0,'#999999'],[.3332,'#999999'],[.3333,'#318b62'],[.6665,'#318b62'],[.6666,'#e6ac52'],[1,'#e6ac52']]
    def arrays(z):
        return [v[z],np.where(ls[z]>0,labels[z],np.nan),vs[z]]
    for j,(a,cs,zmax) in enumerate(zip(arrays(z0),('Gray',label_colors,cover_colors),(1,4,3)),1):
        slices.add_trace(go.Heatmap(z=a,zmin=0,zmax=zmax,colorscale=cs,showscale=False,hoverongaps=False),row=1,col=j)
        slices.update_yaxes(autorange='reversed',scaleanchor='x' if j==1 else 'x'+str(j),row=1,col=j)
    slices.update_layout(height=400,title='Cortes virtuais paralelos — cinza = intensidade desconhecida',
        plot_bgcolor='#999999',sliders=[dict(active=z0,currentvalue=dict(prefix='Z (mm): '),steps=[
            dict(method='restyle',args=[{'z':arrays(z)}],label=f'{z*spacing[0]:g}') for z in range(labels.shape[0])])])
    path=Path(path)
    head='''<!doctype html><html lang="pt-BR"><meta charset="utf-8"><title>R1/R2 — protótipo renal 3D</title><style>body{font:16px system-ui;margin:24px auto;max-width:1250px;padding:0 16px;color:#172333}p{line-height:1.5}</style><body><h1>AC-MoE | Família R — protótipo sintético</h1><p><strong>Não clínico.</strong> Arraste para rotacionar, use a roda para aproximar e clique na legenda para ocultar/exibir estruturas. Pontos representam voxels amostrados para exibição, não uma malha de superfície. Círculos: cortes adquiridos sintéticos. Losangos: interpolação. Cinza: intensidade desconhecida. Regiões sem reconstrução não são desenhadas. O AC-MoE não foi executado; rótulos e brilho vêm do phantom.</p>'''
    html=head+scene.to_html(full_html=False,include_plotlyjs=True)+slices.to_html(full_html=False,include_plotlyjs=False)
    path.write_text(html+'<p>Estruturas: preto = fundo; ocre = córtex; azul = medula; roxo = CEC; cinza = desconhecido. Cobertura: verde = adquirido; amarelo = interpolado; cinza = desconhecido. Brilho de 0 a 1 em unidades arbitrárias.</p></body></html>',encoding='utf-8')
    return path
