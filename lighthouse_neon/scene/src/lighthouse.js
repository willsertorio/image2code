import * as THREE from 'three';

const OCT_ROT = Math.PI / 8;

function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function makePaintTexture() {
  const width = 512;
  const height = 1024;
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');
  const rand = mulberry32(1234);

  ctx.fillStyle = '#ffffff';
  ctx.fillRect(0, 0, width, height);

  for (let i = 0; i < 160; i++) {
    const x = rand() * width;
    const y = rand() * height;
    const w = 2 + rand() * 7;
    const h = 80 + rand() * 340;
    const a = 0.025 + rand() * 0.045;
    ctx.fillStyle = `rgba(120,104,88,${a.toFixed(4)})`;
    ctx.fillRect(x, y, w, h);
  }

  const bottomStart = height * 0.86;
  const bottomGrad = ctx.createLinearGradient(0, bottomStart, 0, height);
  bottomGrad.addColorStop(0, 'rgba(112,100,88,0)');
  bottomGrad.addColorStop(1, 'rgba(112,100,88,0.28)');
  ctx.fillStyle = bottomGrad;
  ctx.fillRect(0, bottomStart, width, height - bottomStart);

  const topEnd = height * 0.06;
  const topGrad = ctx.createLinearGradient(0, 0, 0, topEnd);
  topGrad.addColorStop(0, 'rgba(120,100,84,0.16)');
  topGrad.addColorStop(1, 'rgba(120,100,84,0)');
  ctx.fillStyle = topGrad;
  ctx.fillRect(0, 0, width, topEnd);

  ctx.fillStyle = 'rgba(100,90,80,0.05)';
  for (let i = 0; i < 2500; i++) {
    const x = rand() * width;
    const y = rand() * height;
    ctx.fillRect(x, y, 2, 2);
  }

  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.wrapS = THREE.RepeatWrapping;
  texture.anisotropy = 4;
  return texture;
}

function makeMat(color, roughness = 0.9, extra = {}) {
  return new THREE.MeshStandardMaterial({ color, roughness, ...extra });
}

function buildTower(parent) {
  const paintTex = makePaintTexture();
  const whiteFlat = makeMat('#e2ddd4', 0.85, { flatShading: true, map: paintTex });
  const plinthMat = makeMat('#b3aea6', 0.95, { flatShading: true });
  const deckMat = makeMat('#d6d2ca', 0.9, { flatShading: true });
  const railMat = makeMat('#55524e', 0.6, { metalness: 0.3 });

  const plinth = new THREE.Mesh(new THREE.CylinderGeometry(3.05, 3.05, 0.9, 8), plinthMat);
  plinth.position.y = 11.7;
  plinth.rotation.y = OCT_ROT;
  parent.add(plinth);

  const shaft = new THREE.Mesh(new THREE.CylinderGeometry(2.0, 2.95, 10.4, 8), whiteFlat);
  shaft.position.y = 17.2;
  shaft.rotation.y = OCT_ROT;
  parent.add(shaft);

  const cornice = new THREE.Mesh(new THREE.CylinderGeometry(2.6, 2.0, 0.5, 8), whiteFlat);
  cornice.position.y = 22.65;
  cornice.rotation.y = OCT_ROT;
  parent.add(cornice);

  const deck = new THREE.Mesh(new THREE.CylinderGeometry(2.85, 2.85, 0.15, 8), deckMat);
  deck.position.y = 22.975;
  deck.rotation.y = OCT_ROT;
  parent.add(deck);

  const postGeo = new THREE.CylinderGeometry(0.026, 0.026, 0.95, 8);
  const postRadius = 2.65;
  const postCount = 16;
  for (let i = 0; i < postCount; i++) {
    const angle = (i * Math.PI * 2) / postCount;
    const post = new THREE.Mesh(postGeo, railMat);
    post.position.set(
      postRadius * Math.sin(angle),
      23.525,
      postRadius * Math.cos(angle)
    );
    parent.add(post);
  }

  const railGeo = new THREE.TorusGeometry(2.65, 0.028, 6, 48);
  for (const ry of [24.0, 23.55]) {
    const rail = new THREE.Mesh(railGeo, railMat);
    rail.rotation.x = Math.PI / 2;
    rail.position.y = ry;
    parent.add(rail);
  }
}

function buildLantern(parent) {
  const redFlat = makeMat('#86141a', 0.6, { metalness: 0.1, flatShading: true });
  const redFlatDouble = makeMat('#86141a', 0.6, {
    metalness: 0.1,
    flatShading: true,
    side: THREE.DoubleSide
  });
  const redSmooth = makeMat('#86141a', 0.6, { metalness: 0.1 });
  const glassMat = makeMat('#a8a29c', 0.15, {
    transparent: true,
    opacity: 0.22,
    side: THREE.DoubleSide,
    depthWrite: false,
    flatShading: true
  });
  const lensMat = makeMat('#b9b4a6', 0.25, {
    transparent: true,
    opacity: 0.5,
    side: THREE.DoubleSide,
    depthWrite: false,
    emissive: '#b9b4a6',
    emissiveIntensity: 0.1
  });
  const lampMat = makeMat('#b9b4a6', 0.4, {
    emissive: '#b9b4a6',
    emissiveIntensity: 0.1
  });

  const lowerBand = new THREE.Mesh(new THREE.CylinderGeometry(1.45, 1.45, 0.95, 8), redFlat);
  lowerBand.position.y = 23.525;
  lowerBand.rotation.y = OCT_ROT;
  parent.add(lowerBand);

  const glass = new THREE.Mesh(
    new THREE.CylinderGeometry(1.36, 1.36, 1.4, 8, 1, true),
    glassMat
  );
  glass.name = 'lanternGlass';
  glass.position.y = 24.7;
  glass.rotation.y = OCT_ROT;
  parent.add(glass);

  const mullionGeo = new THREE.BoxGeometry(0.09, 1.4, 0.09);
  for (let k = 0; k < 8; k++) {
    const angle = OCT_ROT + (k * Math.PI) / 4;
    const mullion = new THREE.Mesh(mullionGeo, redSmooth);
    mullion.position.set(1.4 * Math.sin(angle), 24.7, 1.4 * Math.cos(angle));
    mullion.rotation.y = angle;
    parent.add(mullion);
  }

  const barRing = new THREE.Mesh(
    new THREE.CylinderGeometry(1.4, 1.4, 0.05, 8, 1, true),
    redFlatDouble
  );
  barRing.position.y = 24.7;
  barRing.rotation.y = OCT_ROT;
  parent.add(barRing);

  const lamp = new THREE.Mesh(new THREE.CylinderGeometry(0.4, 0.4, 0.8, 12), lampMat);
  lamp.position.y = 24.65;
  parent.add(lamp);

  const lens = new THREE.Mesh(
    new THREE.CylinderGeometry(0.6, 0.6, 0.95, 12, 1, true),
    lensMat
  );
  lens.position.y = 24.68;
  parent.add(lens);

  const topRing = new THREE.Mesh(new THREE.CylinderGeometry(1.5, 1.5, 0.12, 8), redFlat);
  topRing.position.y = 25.4;
  topRing.rotation.y = OCT_ROT;
  parent.add(topRing);

  const roofProfile = [
    new THREE.Vector2(1.75, 25.4),
    new THREE.Vector2(1.62, 25.52),
    new THREE.Vector2(1.25, 25.85),
    new THREE.Vector2(0.75, 26.2),
    new THREE.Vector2(0.3, 26.4),
    new THREE.Vector2(0.0, 26.45)
  ];
  const roof = new THREE.Mesh(new THREE.LatheGeometry(roofProfile, 8), redFlatDouble);
  roof.rotation.y = OCT_ROT;
  parent.add(roof);

  const ventBall = new THREE.Mesh(new THREE.SphereGeometry(0.2, 12, 10), redSmooth);
  ventBall.position.y = 26.55;
  parent.add(ventBall);

  const finial = new THREE.Mesh(new THREE.CylinderGeometry(0.03, 0.045, 0.4, 8), redSmooth);
  finial.position.y = 26.8;
  parent.add(finial);

  return new Set([glass, lens]);
}

function buildWindows(parent) {
  const frameMat = makeMat('#cfcac2', 0.9);
  const paneMat = makeMat('#5d6672', 0.15, { metalness: 0 });
  const trimMat = makeMat('#c2bdb5', 0.9);

  const frameGeo = new THREE.BoxGeometry(0.72, 1.25, 0.08);
  const paneGeo = new THREE.BoxGeometry(0.48, 1.0, 0.09);
  const barGeo = new THREE.BoxGeometry(0.48, 0.04, 0.1);
  const sillGeo = new THREE.BoxGeometry(0.84, 0.07, 0.16);

  const hoodShape = new THREE.Shape();
  hoodShape.moveTo(-0.43, 0);
  hoodShape.lineTo(0.43, 0);
  hoodShape.lineTo(0, 0.22);
  hoodShape.closePath();
  const hoodGeo = new THREE.ExtrudeGeometry(hoodShape, { depth: 0.14, bevelEnabled: false });

  for (const wy of [14.6, 17.6, 20.9]) {
    const winGroup = new THREE.Group();
    const wallZ = 2.725 - 0.0843 * (wy - 12);
    winGroup.position.set(0, wy, wallZ + 0.03);
    winGroup.rotation.x = -0.084;

    winGroup.add(new THREE.Mesh(frameGeo, frameMat));
    winGroup.add(new THREE.Mesh(paneGeo, paneMat));
    winGroup.add(new THREE.Mesh(barGeo, frameMat));

    const sill = new THREE.Mesh(sillGeo, trimMat);
    sill.position.set(0, -0.66, 0.05);
    winGroup.add(sill);

    const hood = new THREE.Mesh(hoodGeo, trimMat);
    hood.position.set(0, 0.64, -0.02);
    winGroup.add(hood);

    parent.add(winGroup);
  }
}

function buildAnnex(parent) {
  const bodyMat = makeMat('#dcd7ce', 0.9);
  const roofMat = makeMat('#aaa59d', 0.9);
  const doorMat = makeMat('#c9a79b', 0.8, { metalness: 0 });
  const frameMat = makeMat('#e9e2d8', 0.9);

  const shape = new THREE.Shape();
  shape.moveTo(-4.5, 11.3);
  shape.lineTo(-2.4, 11.3);
  shape.lineTo(-2.4, 15.0);
  shape.lineTo(-4.5, 14.4);
  shape.closePath();

  const bodyGeo = new THREE.ExtrudeGeometry(shape, { depth: 2.8, bevelEnabled: false });
  const body = new THREE.Mesh(bodyGeo, bodyMat);
  body.position.z = -1.1;
  parent.add(body);

  const dx = -2.4 - -4.5;
  const dy = 15.0 - 14.4;
  const slopeLen = Math.hypot(dx, dy);
  const slopeAngle = Math.atan2(dy, dx);
  const ux = dx / slopeLen;
  const uy = dy / slopeLen;
  const nx = -uy;
  const ny = ux;
  const leftOverhang = 0.15;
  const slabThick = 0.12;

  const leftX = -4.5 - leftOverhang * ux;
  const leftY = 14.4 - leftOverhang * uy;
  const midX = (leftX + -2.4) * 0.5 + (slabThick * 0.5) * nx;
  const midY = (leftY + 15.0) * 0.5 + (slabThick * 0.5) * ny;

  const roofSlab = new THREE.Mesh(
    new THREE.BoxGeometry(slopeLen + leftOverhang, slabThick, 2.8 + 0.3),
    roofMat
  );
  roofSlab.position.set(midX, midY, 0.3);
  roofSlab.rotation.z = slopeAngle;
  parent.add(roofSlab);

  const doorW = 0.95;
  const doorH = 2.05;
  const doorX = -3.5;
  const doorY = 13.08;
  const doorZ = 1.72;

  const door = new THREE.Mesh(new THREE.BoxGeometry(doorW, doorH, 0.06), doorMat);
  door.position.set(doorX, doorY, doorZ);
  parent.add(door);

  const fw = 0.08;
  const jambGeo = new THREE.BoxGeometry(fw, doorH, 0.08);
  const headerGeo = new THREE.BoxGeometry(doorW + fw * 2, fw, 0.08);

  const leftJamb = new THREE.Mesh(jambGeo, frameMat);
  leftJamb.position.set(doorX - doorW * 0.5 - fw * 0.5, doorY, doorZ);
  parent.add(leftJamb);

  const rightJamb = new THREE.Mesh(jambGeo, frameMat);
  rightJamb.position.set(doorX + doorW * 0.5 + fw * 0.5, doorY, doorZ);
  parent.add(rightJamb);

  const topFrame = new THREE.Mesh(headerGeo, frameMat);
  topFrame.position.set(doorX, doorY + doorH * 0.5 + fw * 0.5, doorZ);
  parent.add(topFrame);

  const bottomFrame = new THREE.Mesh(headerGeo, frameMat);
  bottomFrame.position.set(doorX, doorY - doorH * 0.5 - fw * 0.5, doorZ);
  parent.add(bottomFrame);
}

function buildPerson(opts) {
  const H = opts.height;
  const person = new THREE.Group();
  const shoeMat = makeMat('#1a1a1c', 0.9, { metalness: 0 });
  const legMat = makeMat(opts.legs, 0.9, { metalness: 0 });
  const jacketMat = makeMat(opts.jacket, 0.9, { metalness: 0 });
  const skinMat = makeMat(opts.skin, 0.9, { metalness: 0 });
  const hairMat = makeMat(opts.hair, 0.9, { metalness: 0, side: THREE.DoubleSide });

  const legH = 0.47 * H;
  const legRadius = 0.04 * H;
  const legGap = 0.09 * H;
  const legX = legGap * 0.5 + legRadius;

  const shoeGeo = new THREE.BoxGeometry(0.076 * H, 0.035 * H, 0.11 * H);
  const legGeo = new THREE.CylinderGeometry(legRadius, 0.038 * H, legH, 10);
  for (const sx of [-legX, legX]) {
    const shoe = new THREE.Mesh(shoeGeo, shoeMat);
    shoe.position.set(sx, 0.0175 * H, 0.018 * H);
    person.add(shoe);

    const leg = new THREE.Mesh(legGeo, legMat);
    leg.position.set(sx, legH * 0.5, 0);
    person.add(leg);
  }

  const torsoW = 0.25 * H;
  const torsoD = 0.14 * H;
  const torsoMainH = 0.33 * H;
  const torsoMain = new THREE.Mesh(
    new THREE.CylinderGeometry(0.48, 0.5, torsoMainH, 14),
    jacketMat
  );
  torsoMain.scale.set(torsoW, 1, torsoD);
  torsoMain.position.y = legH + torsoMainH * 0.5;
  person.add(torsoMain);

  const shoulderH = 0.03 * H;
  const shoulders = new THREE.Mesh(
    new THREE.CylinderGeometry(0.26, 0.48, shoulderH, 14),
    jacketMat
  );
  shoulders.scale.set(torsoW, 1, torsoD);
  shoulders.position.y = legH + torsoMainH + shoulderH * 0.5;
  person.add(shoulders);

  const armR = 0.025 * H;
  const armLen = 0.24 * H;
  const armGeo = new THREE.CapsuleGeometry(armR, armLen, 4, 8);
  const handGeo = new THREE.SphereGeometry(0.02 * H, 8, 8);
  for (const side of [1, -1]) {
    const arm = new THREE.Mesh(armGeo, jacketMat);
    arm.position.set(side * 0.137 * H, 0.665 * H, 0);
    arm.rotation.z = -side * 0.02;
    arm.rotation.x = side * opts.armSwing;

    const hand = new THREE.Mesh(handGeo, skinMat);
    hand.position.set(0, -0.148 * H, 0);
    arm.add(hand);

    person.add(arm);
  }

  const neck = new THREE.Mesh(
    new THREE.CylinderGeometry(0.026 * H, 0.03 * H, 0.05 * H, 8),
    skinMat
  );
  neck.position.y = 0.85 * H;
  person.add(neck);

  const headRadius = 0.07 * H;
  const head = new THREE.Mesh(new THREE.SphereGeometry(headRadius, 12, 10), skinMat);
  head.position.y = 0.935 * H;
  person.add(head);

  const hair = new THREE.Mesh(
    new THREE.SphereGeometry(0.074 * H, 14, 10, 0, Math.PI * 2, 0, Math.PI * 0.56),
    hairMat
  );
  hair.position.set(0, 0.938 * H, -0.005 * H);
  hair.rotation.x = -0.55;
  person.add(hair);

  return person;
}

function buildPeople(parent) {
  const peopleGroup = new THREE.Group();
  peopleGroup.name = 'people';

  const baseH = 2.05;

  const personA = buildPerson({
    height: baseH,
    jacket: '#2a3242',
    legs: '#75829c',
    skin: '#9a7862',
    hair: '#2a211c',
    armSwing: 0.04
  });
  personA.position.set(-0.38, 12.0, 3.55);
  personA.rotation.y = 0.06;
  peopleGroup.add(personA);

  const personB = buildPerson({
    height: baseH * 0.94,
    jacket: '#35353a',
    legs: '#877d70',
    skin: '#a07e68',
    hair: '#3a2c22',
    armSwing: -0.03
  });
  personB.position.set(0.38, 12.0, 3.63);
  personB.rotation.y = -0.06;
  peopleGroup.add(personB);

  parent.add(peopleGroup);
}

function buildRockHandrail(ctx, parent) {
  ctx.scene.updateMatrixWorld(true);

  const targets = [];
  function collectTargets(obj) {
    if (obj === parent) return;
    const name = (obj.name || '').toLowerCase();
    if (name === 'lighthouse' || name === 'water' || name.includes('sky')) return;
    if (obj.isMesh) {
      targets.push(obj);
    }
    for (const child of obj.children) {
      collectTargets(child);
    }
  }
  collectTargets(ctx.scene);

  const raycaster = new THREE.Raycaster();
  const origin = new THREE.Vector3();
  const down = new THREE.Vector3(0, -1, 0);

  const postPositions = [
    { x: -8.2, z: 1.0 },
    { x: -7.1, z: 1.0 }
  ];
  const hitYs = [];

  for (const pos of postPositions) {
    origin.set(pos.x, 60, pos.z);
    raycaster.set(origin, down);
    const hits = raycaster.intersectObjects(targets, false);
    if (!hits.length) return;
    let highestY = -Infinity;
    for (const hit of hits) {
      if (hit.point.y > highestY) highestY = hit.point.y;
    }
    hitYs.push(highestY);
  }

  const railMat = makeMat('#4a4642', 0.6, { metalness: 0.3 });
  const radius = 0.04;
  const postHeight = 0.9;
  const sink = 0.05;
  const postGeo = new THREE.CylinderGeometry(radius, radius, postHeight, 10);

  const topPoints = [];
  for (let i = 0; i < postPositions.length; i++) {
    const baseY = hitYs[i] - sink;
    const post = new THREE.Mesh(postGeo, railMat);
    post.position.set(postPositions[i].x, baseY + postHeight * 0.5, postPositions[i].z);
    parent.add(post);
    topPoints.push(new THREE.Vector3(postPositions[i].x, baseY + postHeight, postPositions[i].z));
  }

  const dir = new THREE.Vector3().subVectors(topPoints[1], topPoints[0]);
  const railLength = dir.length() + radius * 2;
  const topRail = new THREE.Mesh(
    new THREE.CylinderGeometry(radius, radius, railLength, 10),
    railMat
  );
  topRail.position.copy(topPoints[0]).add(topPoints[1]).multiplyScalar(0.5);
  topRail.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir.normalize());
  parent.add(topRail);
}

export async function build(ctx) {
  const group = new THREE.Group();
  group.name = 'lighthouse';

  buildTower(group);
  const noShadow = buildLantern(group);
  buildWindows(group);
  buildAnnex(group);
  buildPeople(group);
  buildRockHandrail(ctx, group);

  group.traverse((obj) => {
    if (obj.isMesh) {
      if (noShadow.has(obj)) {
        obj.castShadow = false;
        obj.receiveShadow = false;
      } else {
        obj.castShadow = true;
        obj.receiveShadow = true;
      }
    }
  });

  ctx.scene.add(group);
}
