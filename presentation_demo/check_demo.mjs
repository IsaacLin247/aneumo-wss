import {chromium} from 'playwright';
import {writeFileSync} from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
const root=path.dirname(fileURLToPath(import.meta.url));
const url=process.env.DEMO_URL||'http://127.0.0.1:8766/';
const browser=await chromium.launch({executablePath:'/usr/bin/google-chrome',headless:true,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-angle=swiftshader']});
const page=await browser.newPage({viewport:{width:1440,height:900},deviceScaleFactor:Number(process.env.DEMO_DPR||1)});
const errors=[],checks=[],requests=[];
page.on('pageerror',e=>errors.push(e.message));page.on('console',m=>{if(m.type()==='error')errors.push(m.text());});page.on('request',r=>requests.push(r.url()));
function check(name,value){checks.push({name,passed:!!value});if(!value)throw Error(name);}
try{
  await page.goto(url);await page.waitForFunction(()=>window.aneumoViewer,{},{timeout:20000});
  check('Exactly five controls',await page.locator('button').count()===5);
  check('Only the requested views',JSON.stringify(await page.locator('button').allTextContents())===JSON.stringify(['Vessel shape','Prediction','CFD reference','Error','Compare']));
  check('Relative L2 value is 15.67 percent',(await page.locator('#relativeError').innerText())==='15.67%');
  check('Error equation is visible',await page.locator('.equation math').isVisible());
  check('Planned physics equation is visible',await page.locator('.physics-equation').isVisible());
  check('Training example is identified',(await page.locator('.error-box').innerText()).includes('Training vessel 4698'));
  for(const mode of ['geometry','prediction','reference','error','compare']){
    await page.locator(`[data-mode="${mode}"]`).click();await page.waitForTimeout(100);
    check(mode+' view changes scene',await page.evaluate(m=>window.aneumoViewer.state.mode===m,mode));
  }
  check('Comparison displays two scenes',await page.locator('#viewB').isVisible());
  const before=await page.evaluate(()=>window.aneumoViewer.views[0].camera.position.toArray());
  await page.mouse.move(350,350);await page.mouse.down();await page.mouse.move(440,420,{steps:7});await page.mouse.up();await page.waitForTimeout(300);
  const cameras=await page.evaluate(()=>window.aneumoViewer.views.map(v=>v.camera.position.toArray()));
  check('Vessel responds to dragging',JSON.stringify(before)!==JSON.stringify(cameras[0]));
  check('Comparison cameras stay linked',cameras[0].every((x,i)=>Math.abs(x-cameras[1][i])<1e-6));
  await page.keyboard.press('r');await page.screenshot({path:path.join(root,'output/minimal-desktop.png')});
  for(const width of [390,320]){
    await page.setViewportSize({width,height:844});await page.waitForTimeout(150);
    check('No horizontal overflow at '+width,await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
    const box=await page.locator('.error-box').boundingBox();check('Error equation fits at '+width,box.x>=0&&box.x+box.width<=width+1);
  }
  await page.screenshot({path:path.join(root,'output/minimal-mobile.png')});
  check('No inference API or third-party requests',requests.every(r=>!r.includes('/api/')&&new URL(r).origin===new URL(url).origin));
  check('No browser errors',errors.length===0);
  const result={url,checks,errors};writeFileSync(path.join(root,'output/minimal-browser-checks.json'),JSON.stringify(result,null,2));
  console.log(JSON.stringify({checks:checks.length,errors}));
}finally{await browser.close();}
