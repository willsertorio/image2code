import * as THREE from 'three';

const OCT_ROT = Math.PI / 8;

function makeMat(color, roughness = 0.9, extra = {}) {
  return new THREE.MeshStandardMaterial({ color, roughness, ...extra });
}

function buildTower(parent) {
  const whiteFlat = makeMat('#d8d6d2', 0.9, { flatShading: true });
  const plinthMat = makeMat('#bdb9b3', 0.9, { flatShading: true });
  const deckMat = makeMat('#cfcdc9', 0.9, { flatShading: true });
  const railMat = makeMat('#8c8c8c', 0.6);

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

  const postGeo = new THREE.CylinderGeometry(0.035, 0.035, 0.95, 8);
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

  const railGeo = new THREE.TorusGeometry(2.65, 0.03, 6, 48);
  for (const ry of [24.0, 23.55]) {
    const rail = new THREE.Mesh(railGeo, railMat);
    rail.rotation.x = Math.PI / 2;
    rail.position.y = ry;
    parent.add(rail);
  }
}

function buildLantern(parent) {
  const redFlat = makeMat('#b3261e', 0.6, { flatShading: true });
  const redFlatDouble = makeMat('#b3261e', 0.6, {
    flatShading: true,
    side: THREE.DoubleSide
  });
  const redSmooth = makeMat('#b3261e', 0.6);
  const glassMat = makeMat('#a23a34', 0.15, {
    transparent: true,
    opacity: 0.6,
    side: THREE.DoubleSide,
    depthWrite: false,
    flatShading: true
  });
  const lampMat = makeMat('#fff1cf', 0.4, {
    emissive: '#ffd9a0',
    emissiveIntensity: 0.6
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

  return glass;
}

function buildWindows(parent) {
  const frameMat = makeMat('#c6c4c0', 0.9);
  const paneMat = makeMat('#2a2e35', 0.3);
  const lintelMat = makeMat('#bcbab6', 0.9);

  const frameGeo = new THREE.BoxGeometry(0.62, 1.0, 0.06);
  const paneGeo = new THREE.BoxGeometry(0.44, 0.8, 0.07);
  const lintelGeo = new THREE.BoxGeometry(0.76, 0.09, 0.14);

  for (const wy of [14.5, 17.6, 20.8]) {
    const winGroup = new THREE.Group();
    const wallZ = 2.725 - 0.0843 * (wy - 12);
    winGroup.position.set(0, wy, wallZ + 0.03);
    winGroup.rotation.x = -0.084;

    winGroup.add(new THREE.Mesh(frameGeo, frameMat));
    winGroup.add(new THREE.Mesh(paneGeo, paneMat));

    const lintel = new THREE.Mesh(lintelGeo, lintelMat);
    lintel.position.set(0, 0.545, 0.04);
    winGroup.add(lintel);

    parent.add(winGroup);
  }
}

function buildAnnex(parent) {
  const bodyMat = makeMat('#d2d0cc', 0.9);
  const roofMat = makeMat('#b4b0aa', 0.9);
  const doorMat = makeMat('#a5826e', 0.8);
  const frameMat = makeMat('#c6c4c0', 0.9);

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

function buildPerson(legColor, torsoColor) {
  const person = new THREE.Group();
  const legMat = makeMat(legColor, 0.9);
  const torsoMat = makeMat(torsoColor, 0.9);
  const skinMat = makeMat('#b98e74', 0.9);
  const hairMat = makeMat('#1a1512', 0.9);

  const legGeo = new THREE.CylinderGeometry(0.075, 0.065, 0.84, 8);
  for (const lx of [-0.095, 0.095]) {
    const leg = new THREE.Mesh(legGeo, legMat);
    leg.position.set(lx, 0.42, 0);
    person.add(leg);
  }

  const torso = new THREE.Mesh(new THREE.CylinderGeometry(0.19, 0.16, 0.62, 10), torsoMat);
  torso.scale.z = 0.65;
  torso.position.y = 1.15;
  person.add(torso);

  const armGeo = new THREE.CylinderGeometry(0.05, 0.045, 0.6, 6);
  for (const ax of [-0.24, 0.24]) {
    const arm = new THREE.Mesh(armGeo, torsoMat);
    arm.position.set(ax, 1.12, 0);
    person.add(arm);
  }

  const head = new THREE.Mesh(new THREE.SphereGeometry(0.11, 12, 10), skinMat);
  head.position.y = 1.62;
  person.add(head);

  const hair = new THREE.Mesh(new THREE.SphereGeometry(0.118, 12, 10), hairMat);
  hair.position.set(0, 1.65, -0.02);
  person.add(hair);

  return person;
}

function buildPeople(parent) {
  const peopleGroup = new THREE.Group();
  peopleGroup.name = 'people';

  const personA = buildPerson('#23252b', '#1c2029');
  personA.position.set(-0.34, 12.0, 3.6);
  personA.scale.setScalar(1.0);
  peopleGroup.add(personA);

  const personB = buildPerson('#2b2a30', '#2a2326');
  personB.position.set(0.32, 12.0, 3.65);
  personB.scale.setScalar(0.94);
  peopleGroup.add(personB);

  parent.add(peopleGroup);
}

export async function build(ctx) {
  const group = new THREE.Group();
  group.name = 'lighthouse';

  buildTower(group);
  const glass = buildLantern(group);
  buildWindows(group);
  buildAnnex(group);
  buildPeople(group);

  group.traverse((obj) => {
    if (obj.isMesh) {
      if (obj === glass) {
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
