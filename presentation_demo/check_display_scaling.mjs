import {chromium} from 'playwright';
import assert from 'node:assert/strict';
import {writeFileSync} from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';

const root=path.dirname(fileURLToPath(import.meta.url));
const url=process.env.DEMO_URL||'http://127.0.0.1:8766/';
const browser=await chromium.launch({executablePath:'/usr/bin/google-chrome',headless:true,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-angle=swiftshader']});
const results=[],errors=[];
try{
  const displays=[
    ...[1,1.25,1.5,2,3].map(dpr=>({width:1440,height:900,dpr})),
    {width:1709,height:950,dpr:5/3},
    {width:390,height:844,dpr:3},
  ];
  for(const {width,height,dpr} of displays){
    const page=await browser.newPage({viewport:{width,height},deviceScaleFactor:dpr});
    page.on('pageerror',e=>errors.push(e.message));
    page.on('console',m=>{if(m.type()==='error')errors.push(m.text());});
    await page.goto(url);
    await page.waitForFunction(()=>window.aneumoViewer);
    for(const mode of ['geometry','prediction','reference','error','compare']){
      await page.locator(`[data-mode="${mode}"]`).click();
      await page.waitForTimeout(100);
      const views=await page.evaluate(()=>window.aneumoViewer.views.filter(v=>v.element.getBoundingClientRect().width>0).map(v=>{
        const container=v.element.getBoundingClientRect(),canvas=v.renderer.domElement.getBoundingClientRect();
        const p=v.camera.position.clone();
        v.camera.updateMatrixWorld(true);v.group.updateWorldMatrix(true,true);
        let minX=Infinity,maxX=-Infinity,minY=Infinity,maxY=-Infinity;
        for(const mesh of [v.wall,v.inlet]){
          const positions=mesh.geometry.attributes.position;
          for(let i=0;i<positions.count;i++){
            p.fromBufferAttribute(positions,i).applyMatrix4(mesh.matrixWorld).project(v.camera);
            const x=canvas.left+(p.x+1)*canvas.width/2,y=canvas.top+(1-p.y)*canvas.height/2;
            minX=Math.min(minX,x);maxX=Math.max(maxX,x);minY=Math.min(minY,y);maxY=Math.max(maxY,y);
          }
        }
        const stacked=window.aneumoViewer.state.mode==='compare'&&innerWidth<=430;
        return {container:container.toJSON(),canvas:canvas.toJSON(),bounds:{minX,maxX,minY,maxY},centerOffset:[(minX+maxX)/2-(container.left+container.width/2),(minY+maxY)/2-(stacked?container.top+container.height/2:innerHeight/2)]};
      }));
      for(const v of views){
        const context=`${width}x${height}, DPR ${dpr}, ${mode}`;
        // Projection checks alone miss an oversized canvas on high-DPI displays.
        for(const dimension of ['x','y','width','height'])assert.ok(Math.abs(v.canvas[dimension]-v.container[dimension])<1,`${context}: canvas ${dimension} differs from container`);
        assert.ok(v.centerOffset.every(n=>Math.abs(n)<1),`${context}: vessel is not centered`);
        const b=v.bounds,c=v.container;
        assert.ok(b.minX>=c.left-1&&b.maxX<=c.right+1&&b.minY>=c.top-1&&b.maxY<=c.bottom+1,`${context}: vessel is clipped`);
      }
      results.push({width,height,dpr,mode,views});
      if(dpr===2&&(mode==='prediction'||mode==='compare'))await page.screenshot({path:path.join(root,`output/dpi-fixed-${mode}.png`)});
    }
    await page.close();
  }
  assert.deepEqual(errors,[],'Browser errors');
  writeFileSync(path.join(root,'output/display-scaling-checks.json'),JSON.stringify({url,results,errors},null,2));
  console.log(JSON.stringify({url,displays:displays.length,modeChecks:results.length,errors}));
}finally{await browser.close();}
